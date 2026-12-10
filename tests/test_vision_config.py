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
