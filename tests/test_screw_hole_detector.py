import math
import unittest
from pathlib import Path
from unittest import mock

import screw_hole_detector
from screw_hole_detector import DetectionError, detect_holes, read_image
from vision_config import DetectorConfig
import cv2
import numpy as np

IMAGE_DIR = Path(__file__).resolve().parents[1] / "image"


def synthetic_part(count=2, dark=False):
    image = np.full((1944, 2592, 3), (66, 57, 59), dtype=np.uint8)
    centers = [(720, 950), (1880, 985)][:count]
    rng = np.random.default_rng(7)
    if dark:
        cv2.rectangle(image, (450, 390), (2150, 1530), (65, 120, 140), -1)
        # Granular silver texture: ~3 px grains, as on the real black parts.
        grains = rng.integers(0, 2, (648, 864), dtype=np.uint8) * 110 + 70
        grains = cv2.resize(grains, (2592, 1944), interpolation=cv2.INTER_NEAREST)
        grains = cv2.cvtColor(grains, cv2.COLOR_GRAY2BGR)
    for center in centers:
        if dark:
            # The copper plating is deliberately NOT concentric: the requested
            # center belongs to the granular ring's outer edge.
            plating = (center[0] + 28, center[1] - 22)
            cv2.ellipse(image, (plating, (740, 720), 7), (65, 120, 140), -1, cv2.LINE_AA)
            cv2.ellipse(image, (plating, (660, 640), 7), (65, 60, 57), -1, cv2.LINE_AA)
            ring = np.zeros(image.shape[:2], np.uint8)
            cv2.ellipse(ring, (center, (500, 496), 7), 255, -1)
            cv2.ellipse(ring, (center, (400, 396), 7), 0, -1)
            image[ring > 0] = grains[ring > 0]
        else:
            cv2.ellipse(image, (center, (740, 720), 7), (65, 120, 140), -1, cv2.LINE_AA)
            cv2.ellipse(image, (center, (430, 410), 7), (65, 60, 57), -1, cv2.LINE_AA)
    image = cv2.GaussianBlur(image, (0, 0), 2)
    return image, np.asarray(centers, dtype=float)


class DetectorTests(unittest.TestCase):
    def test_known_centers(self):
        for dark in (False, True):
            with self.subTest(dark=dark):
                image, expected = synthetic_part(dark=dark)
                holes = detect_holes(image)
                actual = np.array([(hole.x, hole.y) for hole in holes])
                self.assertLess(
                    float(np.linalg.norm(actual - expected, axis=1).max()), 5
                )
                expected_size = (500, 496) if dark else (430, 410)
                method = "granular_ring_outer_edge" if dark else "gold_inner_edge"
                # The texture filter spreads high-contrast synthetic grains
                # outward evenly: the diameter grows, the center does not.
                size_tolerance = 20 if dark else 5
                for hole in holes:
                    self.assertEqual(hole.method, method)
                    self.assertLess(
                        abs(hole.diameter_major - expected_size[0]), size_tolerance
                    )
                    self.assertLess(
                        abs(hole.diameter_minor - expected_size[1]), size_tolerance
                    )

    def test_hough_skipped_when_contours_suffice(self):
        image, _ = synthetic_part()
        with mock.patch.object(
            screw_hole_detector,
            "_hough_candidates",
            wraps=screw_hole_detector._hough_candidates,
        ) as hough:
            detect_holes(image)
        hough.assert_not_called()

    def test_hough_fallback_when_contours_fail(self):
        # Hough alone finds the black part; on the white part it locks onto
        # the outer plating radius, which is why contours go first.
        image, expected = synthetic_part(dark=True)
        with mock.patch.object(
            screw_hole_detector, "_contour_candidates", return_value=[]
        ), mock.patch.object(
            screw_hole_detector,
            "_hough_candidates",
            wraps=screw_hole_detector._hough_candidates,
        ) as hough:
            holes = detect_holes(image)
        hough.assert_called_once()
        actual = np.array([(hole.x, hole.y) for hole in holes])
        self.assertLess(float(np.linalg.norm(actual - expected, axis=1).max()), 5)

    def test_one_hole_is_rejected(self):
        image, _ = synthetic_part(count=1)
        with self.assertRaises(DetectionError):
            detect_holes(image)

    def test_hole_count_one(self):
        image, expected = synthetic_part(count=1)
        holes = detect_holes(image, DetectorConfig(hole_count=1))
        self.assertEqual(len(holes), 1)
        self.assertLess(math.dist((holes[0].x, holes[0].y), expected[0]), 5)

    def test_nonmetal_circles_are_rejected(self):
        image, _ = synthetic_part()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        with self.assertRaises(DetectionError):
            detect_holes(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

    def test_blank_is_rejected(self):
        with self.assertRaises(DetectionError):
            detect_holes(np.zeros((1944, 2592, 3), dtype=np.uint8))

    def test_invalid_input(self):
        for image in (None, np.zeros((10, 10)), np.zeros((0, 0, 3), dtype=np.uint8)):
            with self.subTest(shape=getattr(image, "shape", None)), self.assertRaises(
                ValueError
            ):
                detect_holes(image)

    def test_supplied_images(self):
        paths = sorted(IMAGE_DIR.glob("*.bmp"))
        if not paths:
            self.skipTest(f"no sample images in {IMAGE_DIR} (not tracked by git)")
        for path in paths:
            with self.subTest(path=path.name):
                image = read_image(path)
                holes = detect_holes(image)
                self.assertEqual(len(holes), 2)
                self.assertLess(holes[0].x, holes[1].x)
                for hole in holes:
                    self.assertTrue(0 < hole.x < image.shape[1])
                    self.assertTrue(0 < hole.y < image.shape[0])
                    if "black" in path.stem:
                        self.assertEqual(hole.method, "granular_ring_outer_edge")
                        self.assertGreater(hole.diameter_minor, 440)
                        self.assertLess(hole.diameter_major, 560)
                    else:
                        self.assertEqual(hole.method, "gold_inner_edge")


if __name__ == "__main__":
    unittest.main()
