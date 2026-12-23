import csv
import io
import json
import math
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from screw_hole_detector import DetectionError, write_image
from target_detector import (
    _quarter_turn_centre,
    analyse_target,
    annotate_target,
    describe,
    detect_ring,
    main,
)
from tests.synthetic_target import spot_lit, target_picture, with_specks
from vision_config import Calibration, TargetConfig


class QuarterTurnTests(unittest.TestCase):
    def test_centre_of_a_plus_off_the_window_centre(self):
        weight = np.zeros((41, 41), np.float32)
        weight[12, 4:21] = 1  # plus centred at x=12, y=12
        weight[4:21, 12] = 1
        x, y, match = _quarter_turn_centre(weight)
        self.assertAlmostEqual(x, 12, delta=0.05)
        self.assertAlmostEqual(y, 12, delta=0.05)
        self.assertGreater(match, 0.99)

    def test_l_shape_turns_badly(self):
        weight = np.zeros((41, 41), np.float32)
        weight[20, 20:36] = 1
        weight[20:30, 20] = 1
        self.assertLess(_quarter_turn_centre(weight)[2], 0.7)


class TargetTests(unittest.TestCase):
    def test_ring_and_crossing_sub_pixel(self):
        rng = np.random.default_rng(3)
        for seed in range(5):
            ring = (400 + rng.uniform(-20, 20), 300 + rng.uniform(-20, 20))
            tool = (ring[0] + rng.uniform(-20, 20), ring[1] + rng.uniform(-20, 20))
            angle = rng.uniform(0, 90)
            with self.subTest(seed=seed):
                result = analyse_target(
                    target_picture(ring=ring, tool=tool, angle=angle, seed=seed)
                )
                self.assertEqual(result.ring.kind, "ring")
                self.assertLess(math.dist((result.ring.x, result.ring.y), ring), 0.1)
                self.assertLess(math.dist((result.mark.x, result.mark.y), tool), 0.1)
                self.assertGreater(result.mark.turn_match, 0.9)
                self.assertEqual(result.warnings, ())
                self.assertAlmostEqual(result.ring.outer_diameter_px, 240, delta=2)
                self.assertAlmostEqual(result.ring.inner_diameter_px, 150, delta=2)
                dx, dy = result.offset_px
                self.assertAlmostEqual(dx, tool[0] - ring[0], delta=0.15)
                self.assertAlmostEqual(dy, tool[1] - ring[1], delta=0.15)

    def test_solid_dot(self):
        result = analyse_target(target_picture(inner=None, tool=None, outer=60))
        self.assertEqual(result.ring.kind, "dot")
        self.assertIsNone(result.ring.inner)
        self.assertLess(math.dist((result.ring.x, result.ring.y), (400.3, 300.6)), 0.1)
        self.assertIsNone(result.mark)
        self.assertEqual(result.ring.as_hole().method, "target_dot")

    def test_one_press_is_flagged(self):
        result = analyse_target(target_picture(presses=(0,)))
        self.assertLess(result.mark.turn_match, 0.6)
        self.assertIn("pressed only once", " ".join(result.warnings))

    def test_ink_on_the_black_ring_is_flagged(self):
        result = analyse_target(target_picture(tool=(400.3 + 60, 300.6), half_length=40))
        self.assertEqual(result.ring.kind, "ring")  # hidden ink leaves the ring whole
        self.assertIn("reaches the black ring", " ".join(result.warnings))
        inside = analyse_target(target_picture(tool=(400.3 + 20, 300.6), half_length=40))
        self.assertEqual(inside.warnings, ())

    def test_specks_and_uneven_light(self):
        # As in the first real pictures: specks in the print, and light only in
        # the middle, off centre, so the paper outside is as dark as the print.
        picture = with_specks(spot_lit(target_picture(tool=None), (440, 320), 170, 0.55, 150), 12000)
        true = (400.3, 300.6)

        def error(ring):
            return math.dist((ring.x, ring.y), true)

        with self.assertRaises(DetectionError):
            detect_ring(picture, TargetConfig(speckle_fraction=0, background_fraction=0))
        specks_only = detect_ring(picture, TargetConfig(background_fraction=0))
        ring = detect_ring(picture)
        self.assertEqual(ring.kind, "ring")
        self.assertLess(error(ring), 0.4)
        self.assertLess(error(ring), 0.6 * error(specks_only))
        self.assertLess(math.dist(ring.inner[0], ring.outer[0]), 0.5)

    def test_solid_dot_larger_than_the_background_window(self):
        ring = detect_ring(target_picture(inner=None, tool=None, outer=200))
        self.assertEqual(ring.kind, "dot")
        self.assertLess(math.dist((ring.x, ring.y), (400.3, 300.6)), 0.2)
        self.assertAlmostEqual(ring.outer_diameter_px, 400, delta=4)

    def test_pale_ink_is_found_by_darkness(self):
        pale = (165, 160, 170)  # as grey as in the first real pictures
        result = analyse_target(target_picture(ink=pale))
        self.assertLess(math.dist((result.mark.x, result.mark.y), (406.7, 295.2)), 0.2)
        self.assertGreater(result.mark.turn_match, 0.9)
        self.assertEqual(result.warnings, ())

    def test_small_dot_of_a_needle(self):
        # 0.1 mm at 4.4 um/px is about 23 px.
        result = analyse_target(target_picture(ink=(165, 160, 170), half_length=0.5, line=20))
        self.assertLess(math.dist((result.mark.x, result.mark.y), (406.7, 295.2)), 0.2)
        self.assertGreater(result.mark.turn_match, 0.9)

    def test_empty_ring_has_no_mark(self):
        for picture in (with_specks(target_picture(tool=None)),
                        with_specks(spot_lit(target_picture(tool=None), (440, 320), 170, 0.55, 150), 12000)):
            self.assertIsNone(analyse_target(picture).mark)

    def test_warm_paper_is_not_ink(self):
        # White balance off: paper much yellower than the black print.
        result = analyse_target(target_picture(tool=None, paper=(190, 228, 240)))
        self.assertIsNone(result.mark)

    def test_ring_cut_by_the_edge_is_not_used(self):
        with self.assertRaises(DetectionError):
            detect_ring(target_picture(ring=(60, 300), tool=None))

    def test_nearest_to_centre(self):
        picture = target_picture(ring=(400, 300), outer=60, inner=None, tool=None)
        other = target_picture(ring=(120, 120), outer=50, inner=None, tool=None)
        picture = np.minimum(picture, other)
        ring = detect_ring(picture, TargetConfig(min_diameter_fraction=0.05))
        self.assertLess(math.dist((ring.x, ring.y), (400, 300)), 0.2)

    def test_grey_picture(self):
        grey = target_picture(tool=None)[:, :, 1]
        with self.assertRaises(DetectionError):
            analyse_target(grey)

    def test_describe_and_annotate(self):
        picture = target_picture()
        result = analyse_target(picture)
        lines = describe(result, Calibration(0.0044, 0.0044))
        dx, dy, dx_um, dy_um, length = map(float, re.findall(r"[-+]?\d+\.\d+", lines[2]))
        self.assertAlmostEqual(dx, 6.4, delta=0.1)
        self.assertAlmostEqual(dy_um, -5.4 * 4.4, delta=0.5)
        self.assertAlmostEqual(length, math.hypot(6.4, 5.4) * 4.4, delta=0.5)
        self.assertEqual(annotate_target(picture, result).shape, picture.shape)
        self.assertEqual(len(describe(result)), 3)  # px only without a calibration


class CommandTests(unittest.TestCase):
    def test_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            pictures = folder / "in"
            pictures.mkdir()
            write_image(pictures / "001.png", target_picture())
            write_image(pictures / "002.png", target_picture(tool=None))
            config = folder / "config.json"
            config.write_text(json.dumps(
                {"calibration": {"mm_per_pixel_x": 0.0044, "mm_per_pixel_y": 0.0044}}
            ))
            with redirect_stdout(io.StringIO()) as out:
                code = main([str(pictures), "--output", str(folder / "out"), "--config", str(config)])
            self.assertEqual(code, 0, out.getvalue())
            self.assertTrue((folder / "out" / "001_target.png").is_file())
            with (folder / "out" / "target_results.csv").open(encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["file"] for row in rows], ["001.png", "002.png"])
            self.assertAlmostEqual(float(rows[0]["dx_um"]), 6.4 * 4.4, delta=0.5)
            self.assertEqual(rows[1]["mark_x_px"], "")


if __name__ == "__main__":
    unittest.main()
