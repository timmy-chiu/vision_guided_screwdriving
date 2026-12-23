import csv
import queue
import tempfile
import unittest
from pathlib import Path

import numpy as np

from basler_camera import CameraError, CameraInfo
from calibration_capture import RobotMoved, SampleFolder, load_samples
from calibration_gui import (
    CameraWorker,
    RobotMonitor,
    pose_lines,
    scaled,
    settings_line,
    shot_lines,
    take_shot,
    to_ppm,
)
from robot_pose import RobotPose
from tests.synthetic_target import target_picture
from vision_config import Calibration, VisionConfig

CONFIG = VisionConfig(calibration=Calibration(0.0044, 0.0044))
POSE = RobotPose(512.3, -140.25, 80, 0, 0, 180)


class FakeCamera:
    def __init__(self, image, errors=0):
        self.image, self.errors = image, errors
        self.is_open = False
        self.info = CameraInfo("fake", "1", "192.168.10.201")
        self.grabs = 0

    def open(self):
        if self.errors:
            self.errors -= 1
            raise CameraError("no Basler camera found")
        self.is_open = True

    def close(self):
        self.is_open = False

    def grab(self):
        self.grabs += 1
        return self.image

    def settings(self):
        return {"exposure_us": 5005.0}


class ShotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.folder = SampleFolder(self.root)

    def test_circle_and_robot_position_are_saved(self):
        shot = take_shot(FakeCamera(target_picture()), lambda: POSE, [1.0, 2.0] + [None] * 4,
                         self.folder, CONFIG)
        self.assertEqual(shot.number, 1)
        self.assertAlmostEqual(shot.result.ring.x, 400.3, delta=0.1)
        self.assertEqual(shot.pose[:2], [512.3, -140.25])  # the read one, not the typed one
        for name in ("001.png", "001_target.png"):
            self.assertTrue((self.folder.path / name).is_file())
        samples, notes = load_samples(self.folder.csv_path)  # what --fit reads
        self.assertEqual((samples[0].robot_xy, notes), ((512.3, -140.25), []))
        with self.folder.csv_path.open(encoding="utf-8-sig") as file:
            self.assertNotEqual(next(csv.DictReader(file))["mark_x_px"], "")

    def test_typed_or_missing_robot_position(self):
        camera = FakeCamera(target_picture(tool=None))
        typed = take_shot(camera, lambda: None, [1.0, 2.0] + [None] * 4, self.folder, CONFIG)
        without = take_shot(camera, lambda: None, None, self.folder, CONFIG)
        self.assertEqual(typed.pose[:3], [1.0, 2.0, None])
        self.assertEqual((without.number, without.pose), (2, [None] * 6))
        self.assertEqual(len(load_samples(self.folder.csv_path)[0]), 1)

    def test_no_circle_is_shown_but_not_saved(self):
        picture = target_picture(ring=(60, 300), tool=None)  # cut by the edge
        shot = take_shot(FakeCamera(picture), lambda: None, None, self.folder, CONFIG)
        self.assertIsNone(shot.number)
        self.assertIs(shot.image, picture)
        self.assertIn("找不到圓", shot_lines(shot, (800, 600), CONFIG)[0])
        self.assertEqual(self.folder.count, 0)
        self.assertFalse((self.folder.path / "001.png").exists())

    def test_moving_robot_is_refused(self):
        poses = iter([POSE, RobotPose(512.4, -140.25, 80, 0, 0, 180)])
        with self.assertRaises(RobotMoved):
            take_shot(FakeCamera(target_picture()), lambda: next(poses), None, self.folder, CONFIG)
        self.assertEqual(self.folder.count, 0)

    def test_text(self):
        shot = take_shot(FakeCamera(target_picture()), lambda: POSE, None, self.folder, CONFIG)
        text = "\n".join(shot_lines(shot, (800, 600), CONFIG))
        self.assertRegex(text, r"圓心 A   x = 400\.\d\d   y = 300\.\d\d px")
        self.assertRegex(text, r"離畫面中心   \+0\.\d, \+1\.\d px")
        self.assertRegex(text, r"距離 3\d\.\d µm")  # hypot(6.4, 5.4) px * 4.4
        self.assertNotIn("不可靠", text)
        once = take_shot(FakeCamera(target_picture(presses=(0,))), lambda: None, None,
                         self.folder, CONFIG)
        self.assertIn("B 不可靠", "\n".join(shot_lines(once, (800, 600), CONFIG)))


class DisplayTests(unittest.TestCase):
    def test_scaled_keeps_the_shape(self):
        self.assertEqual(scaled(np.zeros((1942, 2590, 3), np.uint8), (700, 700)).shape, (525, 700, 3))
        self.assertEqual(scaled(np.zeros((10, 20, 3), np.uint8), (1, 1)).shape, (1, 1, 3))

    def test_ppm_is_rgb(self):
        self.assertEqual(to_ppm(np.array([[[1, 2, 3]]], np.uint8)), b"P6 1 1 255\n\x03\x02\x01")

    def test_lines(self):
        self.assertIn("Y = -140.250 mm", pose_lines([1, -140.25, None, None, None, None])[0])
        self.assertIn("Z = —", pose_lines([1, -140.25, None, None, None, None])[0])
        self.assertEqual(settings_line({}), "")
        self.assertEqual(
            settings_line({"exposure_us": 5005, "gain": 0, "balance_red": 1.516,
                           "balance_green": 1, "balance_blue": 1.266}),
            "曝光 5005 µs   增益 0   白平衡 R 1.516  G 1.000  B 1.266",
        )


class WorkerTests(unittest.TestCase):
    def run_worker(self, camera, wanted, shot=False):
        """Events until one of the wanted kind."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        worker = CameraWorker(CONFIG, RobotMonitor(CONFIG), directory.name, camera)
        if shot:
            self.assertTrue(worker.request_shot(None))
            self.assertFalse(worker.request_shot(None))  # one at a time
        worker.start()
        events = []
        try:
            while not events or events[-1][0] != wanted:
                events.append(worker.events.get(timeout=10))
        except queue.Empty:
            self.fail(f"no {wanted}; got {[kind for kind, _ in events]}")
        finally:
            worker.stop()
            worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertFalse(camera.is_open)  # released for pylon Viewer
        return events, Path(directory.name)

    def test_live_picture_and_settings(self):
        events, root = self.run_worker(FakeCamera(target_picture()), "settings")
        kinds = [kind for kind, _ in events]
        self.assertEqual(kinds[0], "status")
        self.assertIn("live", kinds)
        self.assertEqual(list(root.iterdir()), [])  # no empty folder without a shot

    def test_shot(self):
        events, root = self.run_worker(FakeCamera(target_picture()), "shot", shot=True)
        shot, folder = events[-1][1]
        self.assertEqual((shot.number, folder.parent), (1, root))

    def test_camera_away_is_reported(self):
        events, _ = self.run_worker(FakeCamera(target_picture(), errors=1), "status")
        self.assertIn("相機未連線", events[-1][1])


if __name__ == "__main__":
    unittest.main()
