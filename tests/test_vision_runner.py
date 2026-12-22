import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from basler_camera import CameraError
from opcua_io import EquipmentStatus
from screw_hole_detector import DetectionError, Hole, order_holes
from tests.test_vision_cycle import FakePlc
from vision_config import Calibration, ImageLogConfig, PlcConfig, TargetConfig, VisionConfig
from vision_cycle import ErrorCode, HardwareFailure, VisionCycle, VisionFailure
from vision_runner import CameraPoseProvider, ImageSaver, target_detection
from tests.synthetic_target import target_picture


def hole(x, y):
    return Hole(x, y, 100, 100, 0, 1, 0.5, 1, "gold_inner_edge")


# Upper-left and lower-right hole: every side gives a different order.
UPPER_LEFT, LOWER_RIGHT = hole(100, 50), hole(900, 400)


class OrderHolesTests(unittest.TestCase):
    def test_each_side(self):
        holes = [LOWER_RIGHT, UPPER_LEFT]
        self.assertEqual(order_holes(holes, "left"), [UPPER_LEFT, LOWER_RIGHT])
        self.assertEqual(order_holes(holes, "right"), [LOWER_RIGHT, UPPER_LEFT])
        self.assertEqual(order_holes(holes, "top"), [UPPER_LEFT, LOWER_RIGHT])
        self.assertEqual(order_holes(holes, "bottom"), [LOWER_RIGHT, UPPER_LEFT])
        self.assertEqual(order_holes([LOWER_RIGHT], "left"), [LOWER_RIGHT])

    def test_bad_side(self):
        with self.assertRaises(ValueError):
            order_holes([UPPER_LEFT], "middle")


class FakeCamera:
    def __init__(self):
        self.is_open = False
        self.opens = 0
        self.open_error = None
        self.grab_error = None

    def open(self):
        if self.open_error:
            raise CameraError(self.open_error)
        self.opens += 1
        self.is_open = True

    def close(self):
        self.is_open = False

    def grab(self):
        error, self.grab_error = self.grab_error, None
        if error:
            raise CameraError(error)
        return np.zeros((8, 8, 3), np.uint8)


class RecordingSaver:
    def __init__(self):
        self.saved = []

    def save(self, image, ok):
        self.saved.append(ok)


def config(side="left", calibrated=True, unit_mm=0.001):
    calibration = (
        Calibration(mm_per_pixel_x=0.01, mm_per_pixel_y=0.02) if calibrated else Calibration()
    )
    return VisionConfig(plc=PlcConfig(position_unit_mm=unit_mm, pose1_side=side),
                        calibration=calibration)


def provider(holes=(LOWER_RIGHT, UPPER_LEFT), **config_args):
    def detect(image, detector_config):
        if isinstance(holes, Exception):
            raise holes
        return list(holes)

    saver = RecordingSaver()
    return CameraPoseProvider(config(**config_args), FakeCamera(), saver, detect), saver


class CameraPoseProviderTests(unittest.TestCase):
    def test_left_hole_is_pose1(self):
        p, saver = provider()
        p.prepare()
        self.assertEqual(p.locate(p.capture()), [(1.0, 1.0), (9.0, 8.0)])
        self.assertEqual(saver.saved, [True])

    def test_pose1_side_from_config(self):
        p, _ = provider(side="bottom")
        self.assertEqual(p.locate(None), [(9.0, 8.0), (1.0, 1.0)])

    def test_not_found(self):
        p, saver = provider(DetectionError("No reliable hole found"))
        with self.assertRaises(VisionFailure) as caught:
            p.locate(None)
        self.assertEqual(caught.exception.error_code, ErrorCode.NOT_FOUND)
        self.assertEqual(saver.saved, [False])

    def test_out_of_plc_range_is_internal(self):
        p, saver = provider(unit_mm=0.0001)  # 9 mm = 90000 counts > 32767
        with self.assertRaises(VisionFailure) as caught:
            p.locate(None)
        self.assertEqual(caught.exception.error_code, ErrorCode.INTERNAL)
        self.assertEqual(saver.saved, [False])

    def test_uncalibrated_is_internal(self):
        p, _ = provider(calibrated=False)
        with self.assertRaises(VisionFailure) as caught:
            p.locate(None)
        self.assertEqual(caught.exception.error_code, ErrorCode.INTERNAL)

    def test_target_mode_sends_the_ring_centre(self):
        saver = RecordingSaver()
        p = CameraPoseProvider(config(), FakeCamera(), saver, target_detection(TargetConfig()))
        [(x_mm, y_mm)] = p.locate(target_picture(ring=(400.3, 300.6)))
        self.assertAlmostEqual(x_mm, 4.003, delta=0.001)  # 0.01 mm/px
        self.assertAlmostEqual(y_mm, 6.012, delta=0.002)  # 0.02 mm/px
        with self.assertRaises(VisionFailure) as caught:
            p.locate(np.full((600, 800, 3), 230, np.uint8))  # blank paper
        self.assertEqual(caught.exception.error_code, ErrorCode.NOT_FOUND)
        self.assertEqual(saver.saved, [True, False])

    def test_camera_fault_reopens_on_next_capture(self):
        p, _ = provider()
        p.prepare()
        p.camera.grab_error = "device removed"
        with self.assertRaises(HardwareFailure):
            p.capture()
        self.assertFalse(p.camera.is_open)
        p.capture()
        self.assertEqual(p.camera.opens, 2)

    def test_camera_missing(self):
        p, _ = provider()
        p.camera.open_error = "no Basler camera found"
        with self.assertRaises(HardwareFailure):
            p.prepare()
        with self.assertRaises(HardwareFailure):
            p.capture()

    def test_with_vision_cycle(self):
        plc = FakePlc(trigger=1)
        p, _ = provider()
        cycle = VisionCycle(plc, p)
        cycle._ensure_ready()
        result = cycle.poll_once()
        self.assertEqual(result.error_code, ErrorCode.OK)
        values = plc.values
        self.assertEqual(values["ccd_trigger"], 0)
        self.assertEqual(values["vision_result_pose_count"], 2)
        # left hole (100, 50) px -> (1, 1) mm -> Pose[0]
        self.assertEqual(values["vision_result_pose"], [(1000, 1000), (9000, 8000)])
        self.assertEqual(plc.writes[-1], ("vision_result_valid", True))

    def test_camera_fault_in_cycle(self):
        plc = FakePlc(trigger=1)
        p, _ = provider()
        cycle = VisionCycle(plc, p)
        cycle._ensure_ready()
        p.camera.grab_error = "device removed"
        result = cycle.poll_once()
        self.assertEqual(result.error_code, ErrorCode.HARDWARE)
        self.assertEqual(plc.values["ccd_equipment_status"], EquipmentStatus.ERROR)
        plc.values["ccd_trigger"] = 1
        self.assertEqual(cycle.poll_once().error_code, ErrorCode.OK)
        self.assertEqual(plc.values["ccd_equipment_status"], EquipmentStatus.RUNNING)


class ImageSaverTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def saver(self, save, keep_days=14, background=False):
        saver = ImageSaver(ImageLogConfig(save=save, keep_days=keep_days), self.root,
                           background=background)
        self.addCleanup(saver.close)
        return saver

    def saved(self):
        return sorted(p.name for p in (self.root / "captures").rglob("*.png"))

    def test_modes(self):
        image = np.zeros((4, 4, 3), np.uint8)
        for mode, expected in (("none", []), ("failed", ["ng"]), ("all", ["ng", "ok"])):
            with self.subTest(mode=mode):
                saver = self.saver(mode)
                saver.save(image, ok=True)
                saver.save(image, ok=False)
                self.assertEqual(sorted(name[-6:-4] for name in self.saved()), expected)
                for path in (self.root / "captures").rglob("*.png"):
                    path.unlink()

    def test_day_folder_and_background(self):
        saver = self.saver("all", background=True)
        saver.save(np.zeros((4, 4, 3), np.uint8), ok=True)
        saver.close()
        files = list((self.root / "captures").rglob("*.png"))
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].parent.name, f"{datetime.now():%Y-%m-%d}")

    def test_old_day_folders_deleted(self):
        captures = self.root / "captures"
        today = date.today()
        old = captures / f"{today - timedelta(days=3):%Y-%m-%d}"
        kept = captures / f"{today - timedelta(days=2):%Y-%m-%d}"
        other = captures / "keep_me"
        for folder in (old, kept, other):
            folder.mkdir(parents=True)
        self.saver("failed", keep_days=3).save(np.zeros((4, 4, 3), np.uint8), ok=False)
        self.assertFalse(old.exists())
        self.assertTrue(kept.exists() and other.exists())

    def test_relative_directory_under_root(self):
        self.assertEqual(self.saver("failed").directory, self.root / "captures")


if __name__ == "__main__":
    unittest.main()
