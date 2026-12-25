import json
import tempfile
import unittest
from pathlib import Path

from vision_config import CONFIG_PATH, Calibration, DetectorConfig, load_config


class ConfigFileTests(unittest.TestCase):
    def write(self, data, encoding="utf-8"):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "config.json"
        path.write_text(json.dumps(data), encoding=encoding)
        return path

    def test_project_config_loads(self):
        config = load_config(CONFIG_PATH)
        self.assertGreater(config.plc.position_unit_mm, 0)
        self.assertIn(config.detector.max_holes, (1, 2))

    def test_missing_keys_use_defaults(self):
        config = load_config(self.write({"detector": {"max_holes": 1}}))
        self.assertEqual(config.detector.max_holes, 1)
        self.assertEqual(config.detector.min_radius_fraction, DetectorConfig().min_radius_fraction)
        self.assertEqual(config.plc.position_unit_mm, 0.001)
        self.assertFalse(config.calibration.calibrated)

    def test_runner_sections(self):
        config = load_config(self.write({
            "plc": {"pose1_side": "top"},
            "camera": {"serial_number": "40000001", "exposure_us": 8000, "gain_db": 0},
            "images": {"save": "all", "keep_days": 3},
        }))
        self.assertEqual(config.plc.pose1_side, "top")
        self.assertEqual(config.camera.serial_number, "40000001")
        self.assertEqual(config.camera.exposure_us, 8000)
        self.assertIsNone(config.camera.user_set)
        self.assertEqual((config.images.save, config.images.keep_days), ("all", 3))
        defaults = load_config(self.write({}))
        self.assertEqual(defaults.plc.pose1_side, "left")
        self.assertIs(defaults.plc.wait_for_running, True)
        self.assertEqual(defaults.images.save, "failed")
        self.assertIsNone(defaults.robot.rws_url)

    def test_robot_section(self):
        robot = load_config(self.write({
            "robot": {"rws_url": "https://192.168.125.1", "tool": "tScrew", "coordinate": "Wobj"},
        })).robot
        self.assertEqual(robot.rws_url, "https://192.168.125.1")
        self.assertEqual((robot.tool, robot.wobj, robot.coordinate), ("tScrew", "wobj0", "Wobj"))
        self.assertFalse(robot.verify_tls)
        self.assertEqual(robot.image_axes, ((0, 1.0), (1, 1.0)))  # +X, +Y
        turned = load_config(self.write({
            "robot": {"image_x_axis": "-Y", "image_y_axis": "-Z"},
        })).robot
        self.assertEqual(turned.image_axes, ((1, -1.0), (2, -1.0)))
        self.assertIsNone(robot.tool_offset_mm)
        offset = load_config(self.write({"robot": {"tool_offset_mm": [50.162, 0.251, -78]}}))
        self.assertEqual(offset.robot.tool_offset_mm, [50.162, 0.251, -78])

    def test_target_section(self):
        target = load_config(self.write({"target": {"ink_min_blue": 20, "ink_min_area_px": 200}})).target
        self.assertEqual((target.ink_min_blue, target.ink_min_area_px), (20, 200))
        self.assertEqual(target.ink_min_turn_match, 0.6)

    def test_bom_is_accepted(self):
        path = self.write({"plc": {"position_unit_mm": 0.1}}, encoding="utf-8-sig")
        self.assertEqual(load_config(path).plc.position_unit_mm, 0.1)

    def test_rejects_typos_and_bad_values(self):
        for data in (
            {"detectr": {}},
            {"detector": {"min_radius": 0.1}},
            {"detector": {"max_holes": 3}},
            {"detector": {"max_holes": 2.0}},
            {"detector": {"hole_count": 2}},  # renamed to max_holes
            {"detector": {"min_radius_fraction": 0.3}},
            {"detector": {"gold_b_threshold": "130"}},
            {"detector": {"ring_search_min": 0.9}},
            {"plc": {"position_unit_mm": 0}},
            {"calibration": {"mm_per_pixel_x": 0.05}},
            {"calibration": {"mm_per_pixel_x": -0.05, "mm_per_pixel_y": 0.05}},
            {"calibration": []},
            {"plc": {"pose1_side": "Left"}},
            {"plc": {"pose1_side": "center"}},
            {"plc": {"wait_for_running": 0}},
            {"plc": {"wait_for_running": "false"}},
            {"camera": {"exposure_us": 0}},
            {"camera": {"exposure_us": "8000"}},
            {"camera": {"gain_db": -1}},
            {"camera": {"white_balance_rgb": [1.5, 1.0]}},
            {"camera": {"white_balance_rgb": [1.5, 1.0, 0]}},
            {"camera": {"white_balance_rgb": 1.5}},
            {"camera": {"serial_number": 40000001}},  # must be text
            {"camera": {"serial_number": ""}},
            {"camera": {"grab_timeout_ms": 50}},
            {"camera": {"exposure": 8000}},
            {"images": {"save": "ng"}},
            {"images": {"keep_days": 0}},
            {"images": {"directory": None}},
            {"robot": {"rws_url": "192.168.125.1"}},  # scheme missing
            {"robot": {"coordinate": "base"}},
            {"robot": {"tool": ""}},
            {"robot": {"verify_tls": "false"}},
            {"robot": {"ip": "192.168.125.1"}},
            {"robot": {"image_x_axis": "Y"}},  # sign missing
            {"robot": {"image_x_axis": "-y"}},
            {"robot": {"image_x_axis": "-Y", "image_y_axis": "+Y"}},  # same axis
            {"robot": {"tool_offset_mm": [50.0, 0.25]}},
            {"robot": {"tool_offset_mm": [50.0, 0.25, "78"]}},
            {"robot": {"tool_offset_mm": 78.0}},
            {"target": {"min_diameter_fraction": 0.5, "max_diameter_fraction": 0.4}},
            {"target": {"max_diameter_fraction": 1.5}},
            {"target": {"ink_min_blue": 0}},
            {"target": {"ink_min_dark": 0}},
            {"target": {"speckle_fraction": 0.2}},
            {"target": {"speckle_fraction": -0.01}},
            {"target": {"background_fraction": 1.5}},
            {"target": {"ink_min_area_px": 10.5}},
            {"target": {"ink_min_turn_match": 1.2}},
            {"target": {"pin_diameter": 0.3}},
            [],
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                load_config(self.write(data))


class CalibrationTests(unittest.TestCase):
    def test_pixel_to_mm(self):
        calibration = Calibration(
            mm_per_pixel_x=0.02, mm_per_pixel_y=0.025, origin_x_px=1296, origin_y_px=972
        )
        self.assertEqual(calibration.pixel_to_mm(1296, 972), (0.0, 0.0))
        x, y = calibration.pixel_to_mm(1396, 872)
        self.assertAlmostEqual(x, 2.0)
        self.assertAlmostEqual(y, -2.5)

    def test_uncalibrated_refuses_to_convert(self):
        with self.assertRaises(ValueError):
            Calibration().pixel_to_mm(100, 100)


if __name__ == "__main__":
    unittest.main()
