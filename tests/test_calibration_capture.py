import csv
import io
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from calibration_capture import (
    CSV_FIELDS,
    Sample,
    _angles,
    _axis_text,
    _moved,
    turn_deg,
    analyse,
    fit_pixel_to_robot,
    load_samples,
    main,
    parse_typed_pose,
    sample_row,
)
from robot_pose import RobotPose
from screw_hole_detector import Hole
from target_detector import InkMark

UM_PER_PX = 4.4
CAMERA_TURN_DEG = 0.4
MARK = np.array([500.0, -140.0])  # hole on the table, robot mm
CENTRE_PX = np.array([1768.0, 1768.0])


def camera_axes():
    """Image x ~ robot +X turned by CAMERA_TURN_DEG; image y (down) ~ robot -Y."""
    t = math.radians(CAMERA_TURN_DEG)
    return np.array([math.cos(t), math.sin(t)]), np.array([math.sin(t), -math.cos(t)])


def picture_of_mark(robot_xy):
    """Camera on the arm: where the fixed MARK shows up with the robot at robot_xy."""
    image_x, image_y = camera_axes()
    offset_mm = MARK - np.asarray(robot_xy)
    return CENTRE_PX + np.array([image_x @ offset_mm, image_y @ offset_mm]) * 1000 / UM_PER_PX


def grid_samples(noise_px=0.0, seed=1):
    rng = np.random.default_rng(seed)
    samples = []
    for i, (dx, dy) in enumerate((dx, dy) for dx in (-3, 0, 3) for dy in (-3, 0, 3)):
        robot = (MARK[0] + dx, MARK[1] + dy)
        u, v = picture_of_mark(robot) + rng.normal(0, noise_px, 2)
        samples.append(Sample(str(i + 1), robot, 100.0, (0.0, 0.0, 180.0), (u, v)))
    return samples


class FitTests(unittest.TestCase):
    def test_recovers_scale_turn_and_mirror(self):
        report = analyse(grid_samples())
        self.assertAlmostEqual(report.um_per_px[0], UM_PER_PX, places=6)
        self.assertAlmostEqual(report.um_per_px[1], UM_PER_PX, places=6)
        image_x, image_y = camera_axes()
        np.testing.assert_allclose(report.image_x_in_robot, image_x, atol=1e-9)
        np.testing.assert_allclose(report.image_y_in_robot, image_y, atol=1e-9)
        self.assertTrue(report.mirrored)
        self.assertAlmostEqual(report.axes_angle_deg, 90.0, places=6)
        self.assertLess(np.abs(report.residual_um).max(), 1e-6)
        self.assertEqual(report.repeats, [])
        self.assertIn("robot +X", _axis_text(report.image_x_in_robot))
        self.assertIn("+0.40 deg off", _axis_text(report.image_x_in_robot))
        self.assertIn("robot -Y", _axis_text(report.image_y_in_robot))

    def test_matrix_maps_pixels_to_robot(self):
        samples = grid_samples(noise_px=0.2)
        matrix = fit_pixel_to_robot([s.pixel for s in samples], [s.robot_xy for s in samples])
        u, v = picture_of_mark((MARK[0] + 1.5, MARK[1] - 2.0))
        np.testing.assert_allclose(matrix @ (u, v, 1), (MARK[0] + 1.5, MARK[1] - 2.0), atol=0.003)

    def test_not_mirrored(self):
        samples = [Sample(s.number, s.robot_xy, None, None, (s.pixel[0], -s.pixel[1]))
                   for s in grid_samples()]
        self.assertFalse(analyse(samples).mirrored)

    def test_repeated_position(self):
        samples = grid_samples()
        first = samples[0]
        again = Sample("10", first.robot_xy, None, None, (first.pixel[0] + 1.0, first.pixel[1]))
        report = analyse(samples + [again])
        (position, numbers, spread_um), = report.repeats
        self.assertEqual(numbers, ["1", "10"])
        # Each 0.5 px from their mean; the extra sample moves the fit a little.
        self.assertAlmostEqual(spread_um, UM_PER_PX / 2, delta=0.01)

    def test_needs_both_directions(self):
        line = [s for s in grid_samples() if s.robot_xy[1] == MARK[1]]
        with self.assertRaisesRegex(ValueError, "one line"):
            analyse(line)
        with self.assertRaisesRegex(ValueError, "at least 3"):
            analyse(grid_samples()[:2])


class CaptureHelperTests(unittest.TestCase):
    def test_typed_pose(self):
        self.assertEqual(parse_typed_pose("1.5, -2"), [1.5, -2.0, None, None, None, None])
        self.assertEqual(parse_typed_pose("1 2 3 4 5 6"), [1, 2, 3, 4, 5, 6])
        for text in ("1", "1 2 3 4 5 6 7", "1 x", "nan 2"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_typed_pose(text)

    def test_moved(self):
        still = RobotPose(10, 20, 30, 0, 0, 179.9995)
        self.assertFalse(_moved(still, RobotPose(10.001, 20, 30, 0, 0, -179.9995)))
        self.assertTrue(_moved(still, RobotPose(10.01, 20, 30, 0, 0, 179.9995)))
        self.assertTrue(_moved(still, RobotPose(10, 20, 30, 0.01, 0, 179.9995)))

    def test_turn_near_ey_minus_90(self):
        self.assertAlmostEqual(turn_deg((0, 0, 0), (10, 0, 0)), 10.0)
        self.assertAlmostEqual(turn_deg((0, 0, 180), (0, 0, -179.9)), 0.1)
        # Two readings of the standing arm (camera looking along robot X):
        # EZ and EX change by 0.002 degree, the tool by far less.
        before = RobotPose(290.3823, 143.3940, 785.9685, -95.0254, -85.9845, -83.6345)
        after = RobotPose(290.3820, 143.3946, 785.9697, -95.0273, -85.9842, -83.6325)
        self.assertLess(turn_deg(_angles(before), _angles(after)), 0.001)
        self.assertFalse(_moved(before, after))

    def test_csv_round_trip(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "samples.csv"
        holes = [Hole(100.25, 200.5, 1, 1, 0, 1, 0, 1, "m"), Hole(900, 210, 1, 1, 0, 1, 0, 1, "m")]
        mark = InkMark(105.5, 196.25, 0.93, 900, (80, 170, 130, 220))
        rows = [
            sample_row(1, "001.png", [1, 2, 3, 0, 0, 180], holes, mark),
            sample_row(2, "002.png", [1.5, 2, None, None, None, None], holes[1:]),
            sample_row(3, "003.png", [2, 2, 3, 0, 0, 180], []),
        ]
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            csv.DictWriter(file, fieldnames=CSV_FIELDS).writeheader()
        for row in rows:  # appended one by one, as capture() does
            with path.open("a", newline="", encoding="utf-8-sig") as file:
                csv.DictWriter(file, fieldnames=CSV_FIELDS).writerow(row)

        samples, notes = load_samples(path, hole=1)
        self.assertEqual([s.number for s in samples], ["1", "2"])
        self.assertEqual(samples[0].robot_xy, (1.0, 2.0))
        self.assertEqual(samples[0].pixel, (100.25, 200.5))
        self.assertEqual(samples[0].robot_angles, (0.0, 0.0, 180.0))
        self.assertIsNone(samples[1].robot_z)
        self.assertTrue(any("sample 3 left out: no hole 1" in note for note in notes))
        self.assertTrue(any("number of holes found changed" in note for note in notes))

        samples, _ = load_samples(path, hole=2)
        self.assertEqual([s.number for s in samples], ["1"])
        with path.open(encoding="utf-8-sig") as file:
            saved = list(csv.DictReader(file))
        self.assertEqual(
            [(r["mark_x_px"], r["mark_y_px"], r["turn_match"]) for r in saved],
            [("105.500", "196.250", "0.930"), ("", "", ""), ("", "", "")],
        )

    def test_fit_command(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "samples.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for s in grid_samples(noise_px=0.3):
                hole = Hole(s.pixel[0], s.pixel[1], 1, 1, 0, 1, 0, 1, "m")
                writer.writerow(sample_row(int(s.number), "x.png", [*s.robot_xy, 100, 0, 0, 180], [hole]))
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(main(["--fit", str(path)]), 0)
        text = output.getvalue()
        self.assertIn("9 samples, hole 1; robot moved X 6.000 mm, Y 6.000 mm", text)
        self.assertRegex(text, r"image x \(right\): 4\.(39|40)\d+ um/px, points to robot \+X")
        self.assertRegex(text, r"image y \(down\) : 4\.(39|40)\d+ um/px, points to robot -Y")
        self.assertIn("one axis is mirrored", text)
        self.assertNotIn("WARNING", text)


if __name__ == "__main__":
    unittest.main()
