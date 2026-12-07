import unittest
from pathlib import Path

from screw_hole_detector import DetectionError, detect_holes, read_image
import cv2
import numpy as np

IMAGE_DIR = Path(__file__).resolve().parents[1] / "image"


def synthetic_part(count=2, dark=False):
    image = np.full((1944, 2592, 3), (66, 57, 59), dtype=np.uint8)
    centers = [(720, 950), (1880, 985)][:count]
    if dark:
        cv2.rectangle(image, (450, 390), (2150, 1530), (65, 120, 140), -1)
    for center in centers:
        cv2.ellipse(image, (center, (740, 720), 7), (65, 120, 140), -1, cv2.LINE_AA)
        if dark:
            cv2.ellipse(image, (center, (660, 640), 7), (65, 60, 57), -1, cv2.LINE_AA)
            # The inner reflector is deliberately eccentric: the requested
            # center belongs to the OUTER gold/black interface.
            inner_center = (center[0] + 28, center[1] - 22)
            cv2.ellipse(
                image, (inner_center, (490, 470), 7), (155, 163, 155), -1, cv2.LINE_AA
            )
            cv2.ellipse(
                image, (inner_center, (440, 420), 7), (65, 60, 57), -1, cv2.LINE_AA
            )
        else:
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
                expected_size = (660, 640) if dark else (430, 410)
                for hole in holes:
                    self.assertEqual(hole.method, "gold_inner_edge")
                    self.assertLess(abs(hole.diameter_major - expected_size[0]), 5)
                    self.assertLess(abs(hole.diameter_minor - expected_size[1]), 5)

    def test_one_hole_is_rejected(self):
        image, _ = synthetic_part(count=1)
        with self.assertRaises(DetectionError):
            detect_holes(image)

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
                        self.assertGreater(hole.diameter_minor, 600)
                        self.assertLess(hole.diameter_major, 800)


if __name__ == "__main__":
    unittest.main()
