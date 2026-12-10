"""Locate the two large screw holes. Coordinates refer to original image pixels."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
import sys
import time

# Optional project-local dependency installation, without modifying base Python.
_vendor = Path(__file__).resolve().parent / ".vendor"
if _vendor.is_dir():
    sys.path.insert(0, str(_vendor))
import cv2
import numpy as np


@dataclass(frozen=True)
class DetectorConfig:
    min_radius_fraction: float = 0.085
    max_radius_fraction: float = 0.20
    working_width: int = 1100
    min_coverage: float = 0.60
    max_residual_px: float = 5.0


@dataclass(frozen=True)
class Hole:
    x: float
    y: float
    diameter_major: float
    diameter_minor: float
    angle_deg: float
    edge_coverage: float
    fit_residual_px: float
    score: float
    method: str


class DetectionError(RuntimeError):
    pass


def read_image(path: str | Path) -> np.ndarray:
    encoded = np.fromfile(path, dtype=np.uint8)
    if encoded.size == 0:
        raise ValueError(f"Empty image file: {path}")
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    encoded.tofile(path)


def _ellipse_error(points: np.ndarray, ellipse: tuple) -> np.ndarray:
    (cx, cy), (d1, d2), angle = ellipse
    theta = math.radians(angle)
    delta = points - (cx, cy)
    u = delta[:, 0] * math.cos(theta) + delta[:, 1] * math.sin(theta)
    v = -delta[:, 0] * math.sin(theta) + delta[:, 1] * math.cos(theta)
    return (np.sqrt((u / (d1 / 2)) ** 2 + (v / (d2 / 2)) ** 2) - 1) * min(d1, d2) / 2


def _smooth_polar(polar: np.ndarray) -> np.ndarray:
    # The angle dimension is periodic. Padding avoids a false seam at 0 degrees.
    padded = np.pad(polar, ((12, 12), (0, 0)), mode="wrap")
    return cv2.GaussianBlur(padded, (0, 0), sigmaX=2, sigmaY=3)[12:-12]


def _refine_gold_edge(gold: np.ndarray, candidate: np.ndarray) -> Hole | None:
    """Fit the dark-to-gold boundary, never the reflective ring inside it."""
    cx, cy, radius = map(float, candidate)
    initial = np.array((cx, cy))
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False, dtype=np.float32)
    cosine, sine = np.cos(angles), np.sin(angles)
    for _ in range(3):
        radii = np.arange(radius * 0.82, radius * 1.18, 0.5, dtype=np.float32)
        if len(radii) < 32:
            return None
        mx, my = cx + cosine[:, None] * radii, cy + sine[:, None] * radii
        polar = _smooth_polar(cv2.remap(gold, mx, my, cv2.INTER_LINEAR))
        gradient = (polar[:, 12:] - polar[:, :-12]) / 6
        # Anchor on the FIRST entry into gold. A later scratch on the golden
        # surface can have a stronger gradient than the actual inner boundary.
        crossing = np.argmax(polar >= 130, axis=1)
        gradient_radii = radii[6:-6]
        near_crossing = np.abs(gradient_radii[None, :] - radii[crossing, None]) < 8
        ids = np.argmax(np.where(near_crossing, gradient, -np.inf), axis=1)
        strength = gradient[np.arange(len(angles)), ids]
        # Parabolic interpolation of the radial gradient gives subpixel edges.
        mid = np.clip(ids, 1, gradient.shape[1] - 2)
        before = gradient[np.arange(len(angles)), mid - 1]
        current = gradient[np.arange(len(angles)), mid]
        after = gradient[np.arange(len(angles)), mid + 1]
        denom = before - 2 * current + after
        offset = np.zeros_like(current)
        np.divide(0.5 * (before - after), denom, out=offset, where=np.abs(denom) > 1e-6)
        rr = radii[ids + 6] + np.clip(offset, -0.5, 0.5) * 0.5
        points = np.column_stack((cx + cosine * rr, cy + sine * rr))
        # The transition must enter actual gold, with lower chroma inside.
        inner = cv2.remap(
            gold,
            (cx + cosine * (rr - 12)).reshape(1, -1),
            (cy + sine * (rr - 12)).reshape(1, -1),
            cv2.INTER_LINEAR,
        )[0]
        outer = cv2.remap(
            gold,
            (cx + cosine * (rr + 12)).reshape(1, -1),
            (cy + sine * (rr + 12)).reshape(1, -1),
            cv2.INTER_LINEAR,
        )[0]
        valid = (crossing > 6) & (crossing < polar.shape[1] - 7)
        valid &= (strength > 0.25) & (outer > 130) & (outer - inner > 5)
        valid &= (ids > 2) & (ids < gradient.shape[1] - 3)
        keep = valid.copy()
        if keep.mean() < 0.55:
            return None
        for _ in range(5):
            ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
            residuals = np.abs(_ellipse_error(points, ellipse))
            cutoff = max(2.0, min(10.0, float(np.median(residuals[keep])) * 3))
            keep = valid & (residuals < cutoff)
            if keep.mean() < 0.55:
                return None
        ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
        (cx, cy), (d1, d2), angle = ellipse
        radius = (d1 + d2) / 4
    if (
        min(d1, d2) / max(d1, d2) < 0.8
        or np.linalg.norm(np.array((cx, cy)) - initial) > radius * 0.18
    ):
        return None
    residual = float(np.sqrt(np.mean(_ellipse_error(points[keep], ellipse) ** 2)))
    coverage = float(keep.mean())
    score = coverage * float(np.median(strength[keep])) / (1 + residual * 0.1)
    return Hole(
        float(cx),
        float(cy),
        float(max(d1, d2)),
        float(min(d1, d2)),
        float(angle),
        coverage,
        residual,
        score,
        "gold_inner_edge",
    )


def _texture_map(image: np.ndarray) -> np.ndarray:
    """Local high-frequency energy: high on the granular silver ring, low on
    the smooth dark ring around it and on the white part's smooth bore."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    detail = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 3))
    return cv2.GaussianBlur(detail, (0, 0), 4)


def _sample_granular_edge(
    texture: np.ndarray, cx: float, cy: float, r_min: float, r_max: float
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Outer edge of the textured ring along 720 rays.

    Scans each ray from the smooth dark ring inward and takes the first point
    whose texture rises above the dark-ring level toward the ring level. Scanning
    from outside avoids stopping in dark gaps between grains.
    Returns edge points, per-ray validity, ring level and dark-ring level.
    """
    radii = np.arange(r_min, r_max, 0.5, dtype=np.float32)
    if len(radii) < 64:
        return None
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False, dtype=np.float32)
    cosine, sine = np.cos(angles), np.sin(angles)
    polar = cv2.remap(
        texture,
        cx + cosine[:, None] * radii,
        cy + sine[:, None] * radii,
        cv2.INTER_LINEAR,
    )
    # Smooth along the angle only; radial blur would move the edge.
    polar = np.pad(polar, ((6, 6), (0, 0)), mode="wrap")
    polar = cv2.GaussianBlur(polar, (0, 0), sigmaX=0.1, sigmaY=2)[6:-6]
    peak = polar.max(axis=1)
    ring_level = float(np.median(peak))
    dark_level = float(np.median(polar[:, -32:]))
    # 30% of the way up: the outermost sparse grains still count as ring. The
    # fitted center moves < 0.5 px between 30% and 50%; only the radius does.
    threshold = dark_level + (ring_level - dark_level) * 0.3
    above = polar >= threshold
    n = polar.shape[1]
    # Index of the first sample below threshold after the outermost "above".
    first_below = n - np.argmax(above[:, ::-1], axis=1)
    valid = above.any(axis=1) & (first_below < n - 8) & (peak > threshold * 1.4)
    index = np.clip(first_below, 1, n - 1)
    rows = np.arange(len(angles))
    inside, outside = polar[rows, index - 1], polar[rows, index]
    fraction = np.clip(
        (inside - threshold) / np.maximum(inside - outside, 1e-6), 0, 1
    )
    edge_radius = radii[index - 1] + fraction * 0.5
    points = np.column_stack((cx + cosine * edge_radius, cy + sine * edge_radius))
    return points, valid, ring_level, dark_level


def _refine_granular_ring(
    texture: np.ndarray, hole: Hole
) -> tuple[bool, Hole | None]:
    """Black parts: fit the OUTER edge of the granular silver ring.

    The outer copper plating of black parts is not reliably round, so its
    gold boundary only gives the search region. Returns (ring_present, hole);
    white parts have no granular ring and return (False, None).
    """
    gold_radius = (hole.diameter_major + hole.diameter_minor) / 4
    cx, cy = hole.x, hole.y
    r_min, r_max = gold_radius * 0.45, gold_radius * 0.88
    for iteration in range(3):
        sampled = _sample_granular_edge(texture, cx, cy, r_min, r_max)
        if sampled is None:
            return iteration > 0, None
        points, valid, ring_level, dark_level = sampled
        if iteration == 0 and (
            ring_level < dark_level * 2 or ring_level - dark_level < 4
        ):
            return False, None
        keep = valid.copy()
        if keep.mean() < 0.5:
            return True, None
        for _ in range(5):
            ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
            residuals = np.abs(_ellipse_error(points, ellipse))
            cutoff = max(2.0, min(8.0, float(np.median(residuals[keep])) * 3))
            keep = valid & (residuals < cutoff)
            if keep.mean() < 0.5:
                return True, None
        ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
        (cx, cy), (d1, d2), angle = ellipse
        radius = (d1 + d2) / 4
        # Re-center the search on the ring itself, clear of the gold edge.
        r_min, r_max = radius * 0.7, radius * 1.15
    if (
        min(d1, d2) / max(d1, d2) < 0.9
        or not 0.55 < radius / gold_radius < 0.9
        or math.hypot(cx - hole.x, cy - hole.y) > gold_radius * 0.15
    ):
        return True, None
    residual = float(np.sqrt(np.mean(_ellipse_error(points[keep], ellipse) ** 2)))
    return True, Hole(
        float(cx),
        float(cy),
        float(max(d1, d2)),
        float(min(d1, d2)),
        float(angle),
        float(keep.mean()),
        residual,
        hole.score,
        "granular_ring_outer_edge",
    )


def detect_holes(image: np.ndarray, config: DetectorConfig | None = None) -> list[Hole]:
    """Return two holes sorted by image x. Raise rather than invent missing holes.

    BGR uint8 input. Origin is upper left, x rightward, y downward. Radius
    bounds are relative to min(image height, image width), never image position.
    Fit residual is edge consistency, NOT measured absolute center accuracy.
    """
    config = config or DetectorConfig()
    if (
        image is None
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or image.size == 0
    ):
        raise ValueError("Expected a nonempty BGR uint8 image")
    h, w = image.shape[:2]
    if not 0 < config.min_radius_fraction < config.max_radius_fraction < 0.5:
        raise ValueError("Invalid radius fractions")
    if (
        config.working_width < 32
        or not 0 < config.min_coverage <= 1
        or config.max_residual_px <= 0
    ):
        raise ValueError("Invalid working width or quality thresholds")
    scale = min(1.0, config.working_width / w)
    small = cv2.resize(
        image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    sx, sy = small.shape[1] / w, small.shape[0] / h
    lab_small = cv2.GaussianBlur(
        cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 2], (0, 0), 1.5
    )
    # Stretch chroma for the coarse Hough proposal only; refine in original Lab.
    color_edges = cv2.normalize(lab_small, None, 0, 255, cv2.NORM_MINMAX)
    circles = cv2.HoughCircles(
        color_edges,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min(h, w) * config.min_radius_fraction * scale * 1.5,
        param1=35,
        param2=32,
        minRadius=round(min(h, w) * config.min_radius_fraction * scale),
        maxRadius=round(min(h, w) * config.max_radius_fraction * scale),
    )
    candidates = (
        []
        if circles is None
        else [circle / np.array((sx, sy, (sx + sy) / 2)) for circle in circles[0]]
    )
    _, mask = cv2.threshold(lab_small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        if len(contour) < 30:
            continue
        (cx, cy), (d1, d2), _ = cv2.fitEllipse(contour)
        r = (d1 + d2) / 4 / scale
        ellipse_area = math.pi * d1 * d2 / 4
        if (
            ellipse_area > 0
            and cv2.contourArea(contour) / ellipse_area > 0.75
            and min(d1, d2) / max(d1, d2) > 0.8
        ):
            if (
                min(h, w) * config.min_radius_fraction
                < r
                < min(h, w) * config.max_radius_fraction
            ):
                candidates.append(np.array((cx / sx, cy / sy, r)))
    if not candidates:
        raise DetectionError("No circular hole candidates")
    gold = cv2.GaussianBlur(
        cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32), (0, 0), 3
    )
    found = []
    for candidate in candidates:
        hole = _refine_gold_edge(gold, candidate)
        if (
            hole
            and hole.edge_coverage >= config.min_coverage
            and hole.fit_residual_px <= config.max_residual_px
        ):
            found.append(hole)
    found.sort(key=lambda hole: hole.score, reverse=True)
    selected = []
    for hole in found:
        if all(
            math.hypot(hole.x - other.x, hole.y - other.y)
            > (hole.diameter_major + other.diameter_major) * 0.55
            for other in selected
        ):
            selected.append(hole)
        if len(selected) == 2:
            break
    if len(selected) != 2:
        raise DetectionError(f"Expected 2 reliable holes, found {len(selected)}")
    texture = _texture_map(image)
    refined = []
    for hole in selected:
        ring_present, ring_hole = _refine_granular_ring(texture, hole)
        if not ring_present:
            refined.append(hole)
        elif (
            ring_hole is None
            or ring_hole.edge_coverage < config.min_coverage
            or ring_hole.fit_residual_px > config.max_residual_px
        ):
            # Falling back to the non-round plating edge would be off by
            # 10-20 px, so report failure instead.
            raise DetectionError(
                f"Granular ring near ({hole.x:.0f}, {hole.y:.0f}) found but not fitted reliably"
            )
        else:
            refined.append(ring_hole)
    return sorted(refined, key=lambda hole: hole.x)


def annotate(image: np.ndarray, holes: list[Hole]) -> np.ndarray:
    result = image.copy()
    for i, hole in enumerate(holes, 1):
        center = (round(hole.x), round(hole.y))
        cv2.ellipse(
            result,
            (
                (hole.x, hole.y),
                (hole.diameter_minor, hole.diameter_major),
                hole.angle_deg,
            ),
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.circle(result, center, 5, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(result, center, (0, 0, 255), cv2.MARKER_CROSS, 35, 2)
        cv2.putText(
            result,
            f"{i}: ({hole.x:.2f}, {hole.y:.2f})",
            (center[0] - 180, center[1] - 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    return result


def write_overview(output: Path, records: list[dict]) -> None:
    successful = [record for record in records if record["status"] == "ok"]
    if not successful:
        return
    columns = min(3, len(successful))
    rows = math.ceil(len(successful) / columns)
    canvas = np.full((rows * 400, columns * 520, 3), 240, np.uint8)
    for i, record in enumerate(successful):
        image = read_image(output / f"{Path(record['file']).stem}_detected.png")
        scale = min(520 / image.shape[1], 370 / image.shape[0])
        thumb = cv2.resize(
            image,
            (round(image.shape[1] * scale), round(image.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )
        x, y = i % columns * 520, i // columns * 400
        canvas[y + 30 : y + 30 + thumb.shape[0], x : x + thumb.shape[1]] = thumb
        cv2.putText(
            canvas,
            record["file"],
            (x + 8, y + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )
    write_image(output / "overview.jpg", canvas)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=Path("image"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--min-radius-fraction", type=float, default=0.085)
    parser.add_argument("--max-radius-fraction", type=float, default=0.20)
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    config = DetectorConfig(
        min_radius_fraction=args.min_radius_fraction,
        max_radius_fraction=args.max_radius_fraction,
    )
    paths = (
        [args.input]
        if args.input.is_file()
        else sorted(
            p
            for p in args.input.iterdir()
            if p.suffix.lower() in {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        )
    )
    if not paths:
        parser.error("No input images")
    args.output.mkdir(parents=True, exist_ok=True)
    records, rows = [], []
    for path in paths:
        start = time.perf_counter()
        try:
            image = read_image(path)
            holes = detect_holes(image, config)
            elapsed = (time.perf_counter() - start) * 1000
            write_image(
                args.output / f"{path.stem}_detected.png", annotate(image, holes)
            )
            records.append(
                {
                    "file": path.name,
                    "status": "ok",
                    "elapsed_ms": round(elapsed, 2),
                    "holes": [asdict(hole) for hole in holes],
                }
            )
            for i, hole in enumerate(holes, 1):
                rows.append({"file": path.name, "hole_id": i, **asdict(hole)})
            print(
                path.name,
                [
                    (
                        round(h.x, 2),
                        round(h.y, 2),
                        round(h.edge_coverage, 3),
                        round(h.fit_residual_px, 2),
                    )
                    for h in holes
                ],
                f"{elapsed:.0f} ms",
            )
        except (DetectionError, ValueError, OSError) as exc:
            records.append({"file": path.name, "status": "failed", "error": str(exc)})
            print(f"{path.name}: FAILED: {exc}", file=sys.stderr)
    (args.output / "detections.json").write_text(
        json.dumps(
            {
                "coordinate_system": "original pixels; origin top-left; x right; y down",
                "target_boundary": (
                    "black parts: granular_ring_outer_edge (outer edge of the "
                    "granular silver ring); white parts: gold_inner_edge "
                    "(dark-to-gold interface)"
                ),
                "config": asdict(config),
                "images": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with (args.output / "centers.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["file", "hole_id", *Hole.__dataclass_fields__]
        )
        writer.writeheader()
        writer.writerows(rows)
    write_overview(args.output, records)
    return int(any(record["status"] != "ok" for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
