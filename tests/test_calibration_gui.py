import csv
import math
import queue
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from basler_camera import CameraError, CameraInfo
from calibration_capture import RobotMoved, SampleFolder, load_samples
from calibration_gui import (
    TOUCH_CSV,
    TOUCH_TXT,
    CameraWorker,
    RobotMonitor,
    Shot,
    main,
    make_touch,
    remaining_text,
    screw_target,
    pose_lines,
    scaled,
    settings_line,
    shot_lines,
    summary_line,
    take_shot,
    to_ppm,
    touch_job,
    touch_lines,
)
from robot_pose import RobotPose
from screw_hole_detector import DetectionError, Hole
from tests.synthetic_target import target_picture
from vision_config import Calibration, RobotConfig, VisionConfig

CONFIG = VisionConfig(calibration=Calibration(0.0044, 0.0044))
# The camera looks along robot X; picture right is robot -Y, picture down -Z.
TURNED = RobotConfig(image_x_axis="-Y", image_y_axis="-Z")
AXES = VisionConfig(calibration=Calibration(0.0044, 0.0044), robot=TURNED)
OFFSET = VisionConfig(calibration=Calibration(0.0044, 0.0044),
                      robot=RobotConfig(image_x_axis="-Y", image_y_axis="-Z",
                                        tool_offset_mm=[50.0, 0.25, 78.0]))
POSE = RobotPose(512.3, -140.25, 80, 0, 0, 180)
PICTURE = np.zeros((600, 800, 3), np.uint8)
SHOT_POSE = [290.0, 143.0, 783.0, 0.0, 0.0, 180.0]


def hole(x, y):
    return Hole(x, y, 300.0, 290.0, 0.0, 1.0, 0.5, 1.0, "test")


def found(*holes):
    """detect_holes replaced: these holes, in this order."""
    return mock.patch("calibration_gui.detect_holes", return_value=list(holes))


def saved_shot(holes=(hole(200, 310), hole(600, 300)), pose=SHOT_POSE):
    return Shot(PICTURE, list(holes), list(pose), 1)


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


class FolderTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.folder = SampleFolder(self.root)


class HoleShotTests(FolderTestCase):
    def test_holes_in_pose_order_are_saved(self):
        with found(hole(600, 300), hole(200, 310)):
            shot = take_shot(FakeCamera(PICTURE), lambda: POSE, None, self.folder, AXES)
        self.assertEqual(shot.number, 1)
        self.assertEqual([h.x for h in shot.holes], [200, 600])  # pose1_side left
        self.assertEqual(shot.pose[:2], [512.3, -140.25])
        for name in ("001.png", "001_holes.png"):
            self.assertTrue((self.folder.path / name).is_file())
        samples, notes = load_samples(self.folder.csv_path, hole=2)  # what --fit reads
        self.assertEqual((samples[0].pixel, notes), ((600.0, 300.0), []))
        text = "\n".join(shot_lines(shot, (800, 600), AXES))
        self.assertIn("孔 1   x = 200.00   y = 310.00 px   直徑 295 px", text)
        self.assertIn("相機座標   x = 0.880   y = 1.364 mm   → 手臂 ΔY -0.880   ΔZ -1.364", text)
        self.assertIn("孔 2   x = 600.00", text)

    def test_no_hole_is_shown_but_not_saved(self):
        with mock.patch("calibration_gui.detect_holes",
                        side_effect=DetectionError("No reliable hole found")):
            shot = take_shot(FakeCamera(PICTURE), lambda: None, None, self.folder, CONFIG)
        self.assertIsNone(shot.number)
        self.assertIs(shot.image, PICTURE)
        self.assertEqual(shot_lines(shot, (800, 600), CONFIG),
                         ["找不到孔，這張沒有存。", "No reliable hole found"])
        self.assertEqual(self.folder.count, 0)

    def test_without_calibration_no_camera_mm(self):
        with found(hole(200, 310)):
            shot = take_shot(FakeCamera(PICTURE), lambda: POSE, None, self.folder, VisionConfig())
        lines = shot_lines(shot, (800, 600), VisionConfig())
        self.assertNotIn("相機座標   x", "\n".join(lines))
        self.assertIn("算不出相機座標", lines[-1])


class TargetShotTests(FolderTestCase):
    def test_circle_and_robot_position_are_saved(self):
        shot = take_shot(FakeCamera(target_picture()), lambda: POSE, [1.0, 2.0] + [None] * 4,
                         self.folder, CONFIG, target=True)
        self.assertEqual(shot.number, 1)
        self.assertAlmostEqual(shot.target.ring.x, 400.3, delta=0.1)
        self.assertEqual(shot.holes[0].x, shot.target.ring.x)
        self.assertEqual(shot.pose[:2], [512.3, -140.25])  # the read one, not the typed one
        for name in ("001.png", "001_target.png"):
            self.assertTrue((self.folder.path / name).is_file())
        samples, notes = load_samples(self.folder.csv_path)  # what --fit reads
        self.assertEqual((samples[0].robot_xy, notes), ((512.3, -140.25), []))
        with self.folder.csv_path.open(encoding="utf-8-sig") as file:
            self.assertNotEqual(next(csv.DictReader(file))["mark_x_px"], "")

    def test_typed_or_missing_robot_position(self):
        camera = FakeCamera(target_picture(tool=None))
        typed = take_shot(camera, lambda: None, [1.0, 2.0] + [None] * 4, self.folder, CONFIG,
                          target=True)
        without = take_shot(camera, lambda: None, None, self.folder, CONFIG, target=True)
        self.assertEqual(typed.pose[:3], [1.0, 2.0, None])
        self.assertEqual((without.number, without.pose), (2, [None] * 6))
        self.assertEqual(len(load_samples(self.folder.csv_path)[0]), 1)

    def test_no_circle_is_shown_but_not_saved(self):
        picture = target_picture(ring=(60, 300), tool=None)  # cut by the edge
        shot = take_shot(FakeCamera(picture), lambda: None, None, self.folder, CONFIG,
                         target=True)
        self.assertIsNone(shot.number)
        self.assertIs(shot.image, picture)
        self.assertIn("找不到圓", shot_lines(shot, (800, 600), CONFIG)[0])
        self.assertEqual(self.folder.count, 0)
        self.assertFalse((self.folder.path / "001.png").exists())

    def test_moving_robot_is_refused(self):
        poses = iter([POSE, RobotPose(512.4, -140.25, 80, 0, 0, 180)])
        with self.assertRaises(RobotMoved):
            take_shot(FakeCamera(target_picture()), lambda: next(poses), None, self.folder,
                      CONFIG, target=True)
        self.assertEqual(self.folder.count, 0)

    def test_text(self):
        shot = take_shot(FakeCamera(target_picture()), lambda: POSE, None, self.folder, CONFIG,
                         target=True)
        text = "\n".join(shot_lines(shot, (800, 600), CONFIG))
        self.assertRegex(text, r"圓心 A   x = 400\.\d\d   y = 300\.\d\d px")
        self.assertRegex(text, r"離畫面中心   \+0\.\d, \+1\.\d px")
        self.assertRegex(text, r"距離 3\d\.\d µm")  # hypot(6.4, 5.4) px * 4.4
        self.assertNotIn("不可靠", text)
        once = take_shot(FakeCamera(target_picture(presses=(0,))), lambda: None, None,
                         self.folder, CONFIG, target=True)
        self.assertIn("B 不可靠", "\n".join(shot_lines(once, (800, 600), CONFIG)))


class TouchTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_difference_is_arm_move_minus_camera(self):
        touch = make_touch(saved_shot(), 2, [310.0, 113.0, 793.0, 0.0, 0.0, 180.0], AXES)
        self.assertEqual((touch.names, touch.depth_axis), (("Y", "Z"), 0))
        self.assertEqual(touch.move_mm, (-30.0, 10.0))  # robot Y, Z
        self.assertEqual(touch.robot_move(0), 20.0)  # X: towards the part
        np.testing.assert_allclose(touch.expected_mm, (-2.64, -1.32))  # hole 2 = 2.64, 1.32 mm
        np.testing.assert_allclose(touch.difference_mm, (-27.36, 11.32))
        self.assertEqual(touch.angle_change_deg, 0.0)
        text = "\n".join(touch_lines(touch))
        self.assertIn("手臂移到第 1 張的孔 2", text)
        self.assertIn("拍照時手臂   X = 290.000 mm   Y = 143.000 mm   Z = 783.000 mm", text)
        self.assertIn("移到孔上       X = 310.000 mm   Y = 113.000 mm   Z = 793.000 mm", text)
        self.assertIn("手臂移動   ΔY = -30.000   ΔZ = +10.000 mm   （ΔX = +20.000 mm）", text)
        self.assertIn("相機座標   x = 2.640   y = 1.320 mm（影像軸向，送 PLC 的值）", text)
        self.assertIn("換成手臂   ΔY = -2.640   ΔZ = -1.320 mm", text)
        self.assertIn("差（手臂 − 相機）   ΔY = -27.360   ΔZ = +11.320 mm", text)
        self.assertNotIn("⚠", text)

    def test_default_axes_are_robot_x_and_y(self):
        touch = make_touch(saved_shot(), 2, [320.0, 133.0, 763.0, 0.0, 0.0, 180.0], CONFIG)
        self.assertEqual((touch.names, touch.depth_axis), (("X", "Y"), 2))
        np.testing.assert_allclose(touch.difference_mm, (30.0 - 2.64, -10.0 - 1.32))

    def test_tool_angle_change_is_warned(self):
        touch = make_touch(saved_shot(), 1, [310.0, 113.0, 793.0, 0.0, 0.0, -179.9], AXES)
        self.assertAlmostEqual(touch.angle_change_deg, 0.1)  # across +-180
        self.assertIn("⚠ 工具角度和拍照時差了 0.10°", "\n".join(touch_lines(touch)))

    def test_what_cannot_be_compared(self):
        arm = [310.0, 113.0, 793.0] + [None] * 3
        for shot, number, pose, reason in (
            (saved_shot(holes=[hole(200, 310)]), 2, arm, "只找到 1 個孔"),
            (saved_shot(pose=[1.0, 2.0] + [None] * 4), 1, arm, "拍照時沒有手臂 Y、Z 座標"),
            (saved_shot(), 1, [310.0, 113.0] + [None] * 4, "沒有手臂 Y、Z 座標"),
            (Shot(PICTURE, [], SHOT_POSE, None), 1, arm, "先拍一張"),
        ):
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                make_touch(shot, number, pose, AXES)

    def test_without_calibration_no_difference(self):
        touch = make_touch(saved_shot(), 1, [310.0, 113.0, 793.0] + [None] * 3,
                           VisionConfig(robot=TURNED))
        self.assertIsNone(touch.difference_mm)
        self.assertIn("無法比對", "\n".join(touch_lines(touch)))
        self.assertEqual(summary_line([touch]), "")

    def test_job_reads_a_still_arm_and_saves_rows(self):
        arm = RobotPose(310.0, 113.0, 793.0, 0, 0, 180)
        pauses = []
        for _ in range(2):
            kind, touch = touch_job(lambda: arm, saved_shot(), 1, None, self.root, AXES,
                                    pause=lambda: pauses.append(1))
            self.assertEqual(kind, "touch")
        self.assertEqual(len(pauses), 2)  # read, pause, read again
        with (self.root / TOUCH_CSV).open(encoding="utf-8-sig") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 2)  # one header
        self.assertEqual(
            {key: rows[0][key] for key in (
                "hole", "camera_x_mm", "image_x_axis", "image_y_axis", "shot_z", "arm_ex",
                "move_x", "move_y", "move_z", "expect_x", "expect_y", "expect_z",
                "diff_x", "diff_y", "diff_z")},
            {"hole": "1", "camera_x_mm": "0.880000", "image_x_axis": "-Y", "image_y_axis": "-Z",
             "shot_z": "783.000000", "arm_ex": "180.0000",
             "move_x": "20.000000", "move_y": "-30.000000", "move_z": "10.000000",
             "expect_x": "", "expect_y": "-0.880000", "expect_z": "-1.364000",
             "diff_x": "", "diff_y": "-29.120000", "diff_z": "11.364000"},
        )

    def test_report_for_notepad(self):
        for arm in (RobotPose(310.0, 113.0, 793.0, 0, 0, 180), RobotPose(310.0, 112.96, 793.1, 0, 0, 180)):
            self.assertEqual(touch_job(lambda: arm, saved_shot(), 1, None, self.root, AXES,
                                       pause=lambda: None)[0], "touch")
        raw = (self.root / TOUCH_TXT).read_bytes()
        self.assertTrue(raw.startswith(b"\xef\xbb\xbf"))  # UTF-8 BOM
        self.assertNotIn(b"\n", raw.replace(b"\r\n", b""))  # CRLF only
        lines = raw.decode("utf-8-sig").split("\r\n")
        self.assertIn("軸向　　影像往右 = 手臂 -Y，影像往下 = 手臂 -Z，手臂 X 是相機拍攝的方向（不比對）", lines)
        self.assertEqual([line.split("　", 2)[2] for line in lines if line.startswith("第 ")],
                         ["照片 001.png　孔 1"] * 2)  # 第 n 筆　time　picture　hole
        first = lines.index("拍照時手臂    290.000    143.000    783.000      0.000      0.000    180.000")
        self.assertEqual(lines[first - 1],
                         "　　　　　          X          Y          Z         EZ         EY         EX")
        self.assertEqual(lines[first + 1:first + 6], [
            "移到孔上　    310.000    113.000    793.000      0.000      0.000    180.000",
            "手臂移動　    +20.000    -30.000    +10.000",
            "相機換算　                -0.880     -1.364",
            "差值　　　               -29.120    +11.364",
            "工具轉動　0.000 度",
        ])
        self.assertIn("相機座標　x = 0.880 mm　y = 1.364 mm（影像軸向，送 PLC 的值）", lines)
        self.assertIn("全部 2 筆", lines)
        self.assertIn("差值平均　               -29.140    +11.414", lines)
        self.assertIn("最大減最小                 0.040      0.100", lines)

    def test_report_command(self):
        with mock.patch("builtins.print"):
            self.assertEqual(main(["--report", str(self.root)]), 1)  # no touch.csv yet
        touch_job(lambda: None, saved_shot(), 1, [310.0, 113.0, 793.0] + [None] * 3, self.root,
                  AXES, pause=lambda: None)
        (self.root / TOUCH_TXT).unlink()
        with mock.patch("builtins.print"):
            self.assertEqual(main(["--report", str(self.root)]), 0)
        text = (self.root / TOUCH_TXT).read_text(encoding="utf-8-sig")
        self.assertIn("移到孔上　    310.000    113.000    793.000", text)
        self.assertNotIn("工具轉動", text)  # typed X Y Z only, no angles

    def test_job_moving_arm_is_refused(self):
        poses = iter([RobotPose(310.0, 113.0, 793.0, 0, 0, 180),
                      RobotPose(310.0, 113.01, 793.0, 0, 0, 180)])
        kind, text = touch_job(lambda: next(poses), saved_shot(), 1, None, self.root, AXES,
                               pause=lambda: None)
        self.assertEqual(kind, "message")
        self.assertIn("手臂還在動", text)
        self.assertFalse((self.root / TOUCH_CSV).exists())

    def test_job_typed_position_without_robot(self):
        kind, touch = touch_job(lambda: None, saved_shot(), 1, [310.0, 113.0, 793.0] + [None] * 3,
                                self.root, AXES, pause=lambda: None)
        self.assertEqual((kind, touch.move_mm), ("touch", (-30.0, 10.0)))
        event = touch_job(lambda: None, saved_shot(), 1, None, self.root, AXES,
                          pause=lambda: None)
        self.assertEqual(event, ("message", "沒有記錄：沒有手臂 Y、Z 座標"))

    def test_summary(self):
        touches = [
            make_touch(saved_shot(), 1, [310.0, 113.0, 793.0] + [None] * 3, AXES),
            make_touch(saved_shot(), 2, [310.0, 111.2, 792.9] + [None] * 3, AXES),
        ]
        self.assertEqual(summary_line(touches[:1]),
                         "差的平均（1 筆）  ΔY = -29.120   ΔZ = +11.364 mm")
        self.assertEqual(
            summary_line(touches),
            "差的平均（2 筆）  ΔY = -29.140   ΔZ = +11.292 mm     各筆最大 − 最小  ΔY 40 µm   ΔZ 144 µm",
        )


class ScrewTargetTests(unittest.TestCase):
    """Hole 1 at (200, 310) px = (0.88, 1.364) mm = robot Y -0.88, Z -1.364."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def test_target_is_arm_plus_camera_plus_offset(self):
        target = screw_target(SHOT_POSE, hole(200, 310), OFFSET)
        np.testing.assert_allclose(target, [340.0, 142.37, 859.636, 0.0, 0.0, 180.0])
        self.assertIsNone(screw_target(SHOT_POSE, hole(200, 310), AXES))  # no offset
        self.assertIsNone(screw_target([1.0, 2.0] + [None] * 4, hole(200, 310), OFFSET))
        text = "\n".join(shot_lines(saved_shot(), (800, 600), OFFSET))
        self.assertIn("要鎖的座標   X = 340.000   Y = 142.370   Z = 859.636 mm", text)
        self.assertIn("沒有設定 robot.tool_offset_mm",
                      "\n".join(shot_lines(saved_shot(), (800, 600), AXES)))

    def test_remaining_while_jogging(self):
        shot = saved_shot()
        self.assertEqual(remaining_text(shot, 2, [330.0, 140.0, 850.0], OFFSET),
                         "到第 1 張孔 2 要鎖的位置還差   X = +10.000   Y = +0.610   Z = +9.680 mm")
        there = remaining_text(shot, 1, [340.005, 142.365, 859.64], OFFSET)
        self.assertTrue(there.endswith("（已到位）"), there)
        self.assertEqual(remaining_text(shot, 1, [330.0, 140.0, 850.0], AXES), "")

    def test_record_shows_actual_minus_predicted(self):
        kind, touch = touch_job(lambda: None, saved_shot(), 1, [340.1, 142.27, 859.536, 0, 0, 180],
                                self.root, OFFSET, pause=lambda: None)
        self.assertEqual(kind, "touch")
        np.testing.assert_allclose(touch.miss_mm, [0.1, -0.1, -0.1], atol=1e-9)
        self.assertAlmostEqual(touch.miss_distance_mm, math.hypot(0.1, 0.1))  # Y Z only
        text = "\n".join(touch_lines(touch))
        self.assertIn("預測要鎖   X = 340.000   Y = 142.370   Z = 859.636 mm", text)
        self.assertIn("實際 − 預測   X = +0.100   Y = -0.100   Z = -0.100 mm（YZ 平面距離 0.141 mm）",
                      text)
        with (self.root / TOUCH_CSV).open(encoding="utf-8-sig") as file:
            row = next(csv.DictReader(file))
        self.assertEqual([row[key] for key in ("target_x", "target_z", "miss_x", "miss_y")],
                         ["340.000000", "859.636000", "0.100000", "-0.100000"])
        lines = (self.root / TOUCH_TXT).read_text(encoding="utf-8-sig").splitlines()
        self.assertIn("預測要鎖　    340.000    142.370    859.636", lines)
        self.assertIn("實際減預測     +0.100     -0.100     -0.100", lines)
        self.assertIn("誤差平均　     +0.100     -0.100     -0.100", lines)
        # The offset that would have hit it: the X move, and Y Z of arm move - camera.
        self.assertIn("建議 robot.tool_offset_mm = [50.100, 0.150, 77.900]", lines)

    def test_without_offset_no_prediction(self):
        kind, touch = touch_job(lambda: None, saved_shot(), 1,
                                [340.1, 142.27, 859.536] + [None] * 3, self.root, AXES,
                                pause=lambda: None)
        self.assertIsNone(touch.miss_mm)
        self.assertNotIn("預測", "\n".join(touch_lines(touch)))
        text = (self.root / TOUCH_TXT).read_text(encoding="utf-8-sig")
        self.assertNotIn("預測要鎖　", text)
        self.assertIn("建議 robot.tool_offset_mm = [50.100, 0.150, 77.900]", text)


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
    def run_worker(self, camera, wanted, shot=False, target=True):
        """Events until one of the wanted kind."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        worker = CameraWorker(CONFIG, RobotMonitor(CONFIG), directory.name, camera, target)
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

    def test_hole_shot(self):
        with found(hole(200, 310)):
            events, _ = self.run_worker(FakeCamera(PICTURE), "shot", shot=True, target=False)
        shot, folder = events[-1][1]
        self.assertEqual((shot.number, shot.target, len(shot.holes)), (1, None, 1))
        self.assertTrue((folder / "001_holes.png").is_file())

    def test_camera_away_is_reported(self):
        events, _ = self.run_worker(FakeCamera(target_picture(), errors=1), "status")
        self.assertIn("相機未連線", events[-1][1])


if __name__ == "__main__":
    unittest.main()
