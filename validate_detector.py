"""Geometric/photometric consistency checks; these do not replace labeled truth."""

from pathlib import Path
import argparse
import json
import time
from itertools import permutations
from screw_hole_detector import read_image, detect_holes, DetectionError
from vision_config import CONFIG_PATH, load_config
import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("image"))
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=Path("results/validation.json"))
    parser.add_argument(
        "--labels",
        type=Path,
        help="JSON mapping filename to hole_count manually labeled [x,y] centers",
    )
    parser.add_argument("--tolerance", type=float, default=5)
    args = parser.parse_args()
    paths = sorted(args.input.glob("*.bmp"))
    if not paths:
        parser.error(f"No BMP images found: {args.input}")
    if args.tolerance <= 0:
        parser.error("Tolerance must be positive")
    detector = load_config(args.config).detector
    count = detector.hole_count
    labels = (
        json.loads(args.labels.read_text(encoding="utf-8-sig")) if args.labels else None
    )
    rng = np.random.default_rng(20261117)
    records = []
    for path in paths:
        image = read_image(path)
        try:
            base = np.array([(h.x, h.y) for h in detect_holes(image, detector)])
        except DetectionError as exc:
            records.append(
                {
                    "image": path.name,
                    "variant": "original",
                    "passed": False,
                    "error": str(exc),
                }
            )
            continue
        if labels is not None:
            if path.name not in labels:
                records.append(
                    {
                        "image": path.name,
                        "variant": "absolute_accuracy",
                        "passed": False,
                        "error": "Missing manual labels",
                    }
                )
            else:
                expected = np.asarray(labels[path.name], dtype=float)
                if expected.shape != (count, 2) or not np.isfinite(expected).all():
                    parser.error(
                        f"Invalid labels for {path.name}; expected {count} finite [x,y] pairs"
                    )
                errors = min(
                    (
                        np.linalg.norm(base[list(order)] - expected, axis=1)
                        for order in permutations(range(count))
                    ),
                    key=lambda e: sum(e),
                )
                records.append(
                    {
                        "image": path.name,
                        "variant": "absolute_accuracy",
                        "max_error_px": float(max(errors)),
                        "passed": bool(max(errors) <= args.tolerance),
                    }
                )
        height, width = image.shape[:2]
        translation = np.float64([[1, 0, 37], [0, 1, -29]])
        rotation = cv2.getRotationMatrix2D((width / 2, height / 2), 7, 1)
        resized = cv2.resize(
            image, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA
        )
        variants = [
            (
                "dark_0.8",
                np.clip(image.astype(np.float32) * 0.8, 0, 255).astype(np.uint8),
                base,
            ),
            (
                "bright_1.2",
                np.clip(image.astype(np.float32) * 1.2, 0, 255).astype(np.uint8),
                base,
            ),
            (
                "shift",
                cv2.warpAffine(image, translation, (width, height)),
                base + (37, -29),
            ),
            (
                "rotate_7deg",
                cv2.warpAffine(image, rotation, (width, height)),
                base @ rotation[:, :2].T + rotation[:, 2],
            ),
            ("resize_0.75", resized, (base + 0.5) * 0.75 - 0.5),
            (
                "noise_sigma3",
                np.clip(
                    image.astype(np.float32) + rng.normal(0, 3, image.shape), 0, 255
                ).astype(np.uint8),
                base,
            ),
        ]
        for name, variant, expected in variants:
            try:
                start = time.perf_counter()
                holes = detect_holes(variant, detector)
                actual = np.array([(h.x, h.y) for h in holes])
                errors = min(
                    (
                        np.linalg.norm(actual[list(order)] - expected, axis=1)
                        for order in permutations(range(count))
                    ),
                    key=lambda e: sum(e),
                )
                if name == "resize_0.75":
                    errors /= 0.75
                record = {
                    "image": path.name,
                    "variant": name,
                    "max_center_drift_px": float(max(errors)),
                    "passed": bool(max(errors) <= args.tolerance),
                    "elapsed_ms": (time.perf_counter() - start) * 1000,
                }
            except DetectionError as exc:
                record = {
                    "image": path.name,
                    "variant": name,
                    "passed": False,
                    "error": str(exc),
                }
            records.append(record)
            print(record, flush=True)
    for name, image in [
        ("black", np.zeros((1944, 2592, 3), np.uint8)),
        ("gray", np.full((1944, 2592, 3), 100, np.uint8)),
    ]:
        try:
            detect_holes(image, detector)
            passed = False
        except DetectionError:
            passed = True
        records.append({"image": name, "variant": "reject_blank", "passed": passed})
    report = {
        "note": "Absolute accuracy requires manual labels; transformed-image checks measure self-consistency.",
        "tolerance_px": args.tolerance,
        "has_manual_labels": labels is not None,
        "passed": sum(r["passed"] for r in records),
        "total": len(records),
        "checks": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Passed {report['passed']}/{report['total']}")
    return int(report["passed"] != report["total"])


if __name__ == "__main__":
    raise SystemExit(main())
