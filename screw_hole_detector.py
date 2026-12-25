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

from opcua_io import to_plc_int
from vision_config import CONFIG_PATH, DetectorConfig, VisionConfig, load_config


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


def _refine_gold_edge(
    gold: np.ndarray, candidate: np.ndarray, config: DetectorConfig
) -> Hole | None:
    """Fit the dark-to-gold boundary, never the reflective ring inside it."""
    cx, cy, radius = map(float, candidate)
    initial = np.array((cx, cy))
    gold_level = config.gold_b_threshold
    # Early exit while rejecting outliers; never stricter than min_coverage.
    min_keep = min(0.55, config.min_coverage)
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
        crossing = np.argmax(polar >= gold_level, axis=1)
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
        valid &= (
            (strength > 0.25)
            & (outer > gold_level)
            & (outer - inner > config.gold_min_contrast)
        )
        valid &= (ids > 2) & (ids < gradient.shape[1] - 3)
        keep = valid.copy()
        if keep.mean() < min_keep:
            return None
        for _ in range(5):
            ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
            residuals = np.abs(_ellipse_error(points, ellipse))
            cutoff = max(2.0, min(10.0, float(np.median(residuals[keep])) * 3))
            keep = valid & (residuals < cutoff)
            if keep.mean() < min_keep:
                return None
        ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
        (cx, cy), (d1, d2), angle = ellipse
        radius = (d1 + d2) / 4
    if (
        min(d1, d2) / max(d1, d2) < config.gold_min_axis_ratio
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
    texture: np.ndarray,
    cx: float,
    cy: float,
    r_min: float,
    r_max: float,
    edge_threshold: float,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Outer edge of the textured ring along 720 rays.

    Scans each ray from the smooth dark ring inward and takes the first point
    whose texture rises edge_threshold of the way from the dark-ring level to
    the ring level. Scanning from outside avoids stopping in dark gaps between grains.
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
    # Default 30% of the way up: the outermost sparse grains still count as ring.
    # The fitted center moves < 0.5 px between 30% and 50%; only the radius does.
    threshold = dark_level + (ring_level - dark_level) * edge_threshold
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
    texture: np.ndarray, hole: Hole, config: DetectorConfig
) -> tuple[bool, Hole | None]:
    """Black parts: fit the OUTER edge of the granular silver ring.

    The outer copper plating of black parts is not reliably round, so its
    gold boundary only gives the search region. Returns (ring_present, hole);
    white parts have no granular ring and return (False, None).
    """
    gold_radius = (hole.diameter_major + hole.diameter_minor) / 4
    cx, cy = hole.x, hole.y
    r_min = gold_radius * config.ring_search_min
    r_max = gold_radius * config.ring_search_max
    min_keep = min(0.5, config.min_coverage)
    for iteration in range(3):
        sampled = _sample_granular_edge(
            texture, cx, cy, r_min, r_max, config.ring_edge_threshold
        )
        if sampled is None:
            return iteration > 0, None
        points, valid, ring_level, dark_level = sampled
        # Black vs white part: only black parts have a ring clearly more
        # textured than the smooth dark ring around it.
        if iteration == 0 and (
            ring_level < dark_level * config.ring_min_contrast_ratio
            or ring_level - dark_level < config.ring_min_contrast
        ):
            return False, None
        keep = valid.copy()
        if keep.mean() < min_keep:
            return True, None
        for _ in range(5):
            ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
            residuals = np.abs(_ellipse_error(points, ellipse))
            cutoff = max(2.0, min(8.0, float(np.median(residuals[keep])) * 3))
            keep = valid & (residuals < cutoff)
            if keep.mean() < min_keep:
                return True, None
        ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
        (cx, cy), (d1, d2), angle = ellipse
        radius = (d1 + d2) / 4
        # Re-center the search on the ring itself, clear of the gold edge.
        r_min, r_max = radius * 0.7, radius * 1.15
    if (
        min(d1, d2) / max(d1, d2) < config.ring_min_axis_ratio
        or not 0.55 < radius / gold_radius < 0.9
        or math.hypot(cx - hole.x, cy - hole.y)
        > gold_radius * config.ring_max_center_offset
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


def _contour_candidates(
    lab_small: np.ndarray,
    min_side: int,
    scale: float,
    sx: float,
    sy: float,
    config: DetectorConfig,
) -> list[np.ndarray]:
    """(x, y, r) in original pixels from round, filled Otsu regions of the
    downscaled chroma; thin reflection fragments are rejected."""
    _, mask = cv2.threshold(lab_small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    candidates = []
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
            and min_side * config.min_radius_fraction
            < r
            < min_side * config.max_radius_fraction
        ):
            candidates.append(np.array((cx / sx, cy / sy, r)))
    return candidates


def _refine_candidates(
    gold: np.ndarray, candidates: list[np.ndarray], config: DetectorConfig
) -> list[Hole]:
    found = []
    for candidate in candidates:
        hole = _refine_gold_edge(gold, candidate, config)
        if (
            hole
            and hole.edge_coverage >= config.min_coverage
            and hole.fit_residual_px <= config.max_residual_px
        ):
            found.append(hole)
    return found


def _select_holes(found: list[Hole], count: int) -> list[Hole]:
    """Best-scoring holes first, skipping refits of a hole already selected."""
    selected = []
    for hole in sorted(found, key=lambda hole: hole.score, reverse=True):
        if all(
            math.hypot(hole.x - other.x, hole.y - other.y)
            > (hole.diameter_major + other.diameter_major) * 0.55
            for other in selected
        ):
            selected.append(hole)
        if len(selected) == count:
            break
    return selected


def detect_holes(image: np.ndarray, config: DetectorConfig | None = None) -> list[Hole]:
    """Return every reliable hole found, best first, at most config.max_holes,
    sorted by image x. A hole that already holds a screw is simply not found,
    so 1 hole is a normal result. Raise DetectionError when none is found, or
    when a hole shows a granular ring that cannot be fitted: that hole is open,
    and dropping it would leave it without a screw.

    BGR uint8 input. Origin is upper left, x rightward, y downward. Radius
    bounds are relative to min(image height, image width), never image position.
    Fit residual is edge consistency, NOT measured absolute center accuracy.
    DetectorConfig validates its own values when constructed.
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
    scale = min(1.0, config.working_width / w)
    small = cv2.resize(
        image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )
    sx, sy = small.shape[1] / w, small.shape[0] / h
    lab_small = cv2.GaussianBlur(
        cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 2], (0, 0), 1.5
    )
    # HoughCircles proposals were removed: 0.4-2.4 s per image (textured black
    # parts give many edges), never a hole the contours missed on the samples,
    # and on white parts they lock onto the outer plating radius.
    candidates = _contour_candidates(lab_small, min(h, w), scale, sx, sy, config)
    if not candidates:
        raise DetectionError("No circular hole candidates")
    gold = cv2.GaussianBlur(
        cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32), (0, 0), 3
    )
    selected = _select_holes(
        _refine_candidates(gold, candidates, config), config.max_holes
    )
    if not selected:
        raise DetectionError("No reliable hole found")
    texture = _texture_map(image)
    ring_holes, plain_holes = [], []
    for hole in selected:
        ring_present, ring_hole = _refine_granular_ring(texture, hole, config)
        if not ring_present:
            plain_holes.append(hole)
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
            ring_holes.append(ring_hole)
    # Both holes of a part are the same kind, and every open hole of a black
    # part shows the granular ring. A gold edge without it next to one that
    # has it is a screw head sitting in the hole, not an open hole.
    return sorted(ring_holes or plain_holes, key=lambda hole: hole.x)


_POSE_ORDER = {
    "left": lambda hole: hole.x,
    "right": lambda hole: -hole.x,
    "top": lambda hole: hole.y,
    "bottom": lambda hole: -hole.y,
}


def order_holes(holes: list[Hole], pose1_side: str = "left") -> list[Hole]:
    """Pose order: the hole nearest pose1_side of the image first (plc.pose1_side).

    Image directions: left = smaller x, top = smaller y.
    """
    try:
        key = _POSE_ORDER[pose1_side]
    except KeyError:
        raise ValueError(f"pose1_side must be one of {list(_POSE_ORDER)}") from None
    return sorted(holes, key=key)


def robot_values(hole: Hole, config: VisionConfig) -> dict[str, float | int]:
    """The arm move x_mm/y_mm and the INT values the PLC would receive.

    Empty until calibration and robot.tool_offset_mm are set; without
    x_plc/y_plc when the move does not fit the PLC INT range.
    """
    if not config.calibration.calibrated or config.robot.tool_offset_mm is None:
        return {}
    x_mm, y_mm = config.arm_move_mm(hole.x, hole.y)
    values = {"x_mm": round(x_mm, 4), "y_mm": round(y_mm, 4)}
    unit_mm = config.plc.position_unit_mm
    try:
        return values | {"x_plc": to_plc_int(x_mm, unit_mm), "y_plc": to_plc_int(y_mm, unit_mm)}
    except ValueError:
        return values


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
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(f"Invalid config: {exc}")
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
            # Numbered 1, 2 in the order they go to Pose[0], Pose[1].
            holes = order_holes(detect_holes(image, config.detector), config.plc.pose1_side)
            elapsed = (time.perf_counter() - start) * 1000
            entries = [asdict(hole) | robot_values(hole, config) for hole in holes]
            write_image(
                args.output / f"{path.stem}_detected.png", annotate(image, holes)
            )
            records.append(
                {
                    "file": path.name,
                    "status": "ok",
                    "elapsed_ms": round(elapsed, 2),
                    "holes": entries,
                }
            )
            print(f"{path.name} {elapsed:.0f} ms")
            for i, entry in enumerate(entries, 1):
                rows.append({"file": path.name, "hole_id": i, **entry})
                line = (
                    f"  {i}: px=({entry['x']:.2f}, {entry['y']:.2f})"
                    f" coverage={entry['edge_coverage']:.3f}"
                    f" residual={entry['fit_residual_px']:.2f}"
                )
                if "x_mm" in entry:
                    line += f" arm move mm=({entry['x_mm']:.4f}, {entry['y_mm']:.4f})"
                    line += (
                        f" plc=({entry['x_plc']}, {entry['y_plc']})"
                        if "x_plc" in entry else " plc=(outside the INT range)"
                    )
                print(line)
        except (DetectionError, ValueError, OSError) as exc:
            records.append({"file": path.name, "status": "failed", "error": str(exc)})
            print(f"{path.name}: FAILED: {exc}", file=sys.stderr)
    (args.output / "detections.json").write_text(
        json.dumps(
            {
                "coordinate_system": "original pixels; origin top-left; x right; y down",
                "robot_values": (
                    "x_mm/y_mm = arm move from the picture pose to the hole along the "
                    "robot axes of image x, y: (pixel - origin_px) * mm_per_pixel * axis "
                    "sign + robot.tool_offset_mm; "
                    "x_plc/y_plc = mm / plc.position_unit_mm, rounded half away "
                    "from zero, omitted outside the PLC INT range; all omitted until "
                    "calibration and robot.tool_offset_mm are set"
                ),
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
            stream,
            fieldnames=[
                "file",
                "hole_id",
                *Hole.__dataclass_fields__,
                "x_mm",
                "y_mm",
                "x_plc",
                "y_plc",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    write_overview(args.output, records)
    return int(any(record["status"] != "ok" for record in records))


if __name__ == "__main__":
    raise SystemExit(main())
