"""Printed calibration target: the black ring (or solid dot) and the blue ink
mark the tool leaves when it is pressed twice, at 0 and at 90 degrees.

Ring or dot: the round, colourless dark shape nearest the image centre whose
outline lies fully inside the picture. Its centre comes from an ellipse fitted
to the outer edge, so ink touching the ring does not move it. White specks in
the print are filtered out and uneven light is levelled before the black is
separated from the paper.

Ink mark: pixels bluer than the paper and the black print (Lab b); when no
blue is found (pale ink, white balance off), whatever is darker than the paper
in the blank inside the ring. The second
press is the first one turned 90 degrees about the tool axis, so the two
together look the same after a quarter turn about that axis. The reported
crossing is the point about which the ink best matches itself turned
90 degrees. turn_match (0..1) says how well it matched: a low value means one
press only, or two presses that do not share a centre.

  python target_detector.py <picture or folder> [--output results_target]
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from screw_hole_detector import DetectionError, Hole, read_image, write_image
from vision_config import CONFIG_PATH, Calibration, TargetConfig, load_config

IMAGE_SUFFIXES = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
# A printed circle: minor/major axis ratio, and rms distance of the outline
# from the fitted ellipse as a fraction of the radius.
MIN_ROUNDNESS = 0.85
MAX_FIT_RMS_FRACTION = 0.02
MIN_INLIER_FRACTION = 0.7
# Ink weights are smoothed this much before the quarter-turn match, which
# makes the match peak smooth enough for a sub-pixel position.
INK_SMOOTH_SIGMA_PX = 1.0
INK_WINDOW_MARGIN_PX = 8
# Lightness of paper after the light is levelled.
PAPER_LEVEL = 200
# The paper is taken to be at least this share of the brightest paper, so a dot
# too large for the background window stays dark instead of counting as paper.
MIN_BACKGROUND_SHARE = 0.5

_GREEN, _RED, _BLUE, _WHITE = (0, 200, 0), (0, 0, 255), (255, 0, 160), (255, 255, 255)


@dataclass(frozen=True)
class Ring:
    x: float
    y: float
    outer: tuple  # cv2 ellipse ((cx, cy), (w, h), angle) of the outer edge
    inner: tuple | None  # same for the inner edge; None for a solid dot
    fit_rms_px: float
    inlier_fraction: float

    @property
    def kind(self) -> str:
        return "dot" if self.inner is None else "ring"

    @property
    def outer_diameter_px(self) -> float:
        return sum(self.outer[1]) / 2

    @property
    def inner_diameter_px(self) -> float | None:
        return None if self.inner is None else sum(self.inner[1]) / 2

    def as_hole(self) -> Hole:
        """The ring as a detected hole, for the code that sends holes to the PLC."""
        (w, h), angle = self.outer[1], self.outer[2]
        return Hole(
            x=self.x, y=self.y, diameter_major=max(w, h), diameter_minor=min(w, h),
            angle_deg=angle, edge_coverage=self.inlier_fraction,
            fit_residual_px=self.fit_rms_px, score=min(w, h) / max(w, h),
            method=f"target_{self.kind}",
        )


@dataclass(frozen=True)
class InkMark:
    x: float
    y: float
    turn_match: float
    area_px: int
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 (x1, y1 exclusive)
    reach_px: float | None = None  # farthest ink pixel from the given centre


@dataclass(frozen=True)
class TargetResult:
    ring: Ring
    mark: InkMark | None
    warnings: tuple[str, ...]

    @property
    def offset_px(self) -> tuple[float, float] | None:
        """Ink crossing minus ring centre, image pixels (x right, y down)."""
        if self.mark is None:
            return None
        return self.mark.x - self.ring.x, self.mark.y - self.ring.y


@dataclass(frozen=True)
class _Planes:
    light: np.ndarray  # uint8 lightness, specks filtered, paper levelled to PAPER_LEVEL
    dark: np.ndarray  # uint8 0/255: black print, ink left out
    blueness: np.ndarray  # float32: how much bluer than paper and print, Lab b units


def _level_light(light: np.ndarray, window_fraction: float) -> np.ndarray:
    """Lightness divided by the paper brightness around each pixel. The paper is
    what is left when everything dark and smaller than the window is closed."""
    height, width = light.shape
    step = max(1, min(height, width) // 240)  # the light changes slowly: a small copy will do
    small = cv2.resize(light, (max(1, width // step), max(1, height // step)),
                       interpolation=cv2.INTER_AREA)
    size = max(3, round(window_fraction * min(small.shape))) | 1
    paper = cv2.morphologyEx(
        small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    )
    paper = np.maximum(paper, MIN_BACKGROUND_SHARE * float(np.percentile(paper, 95)))
    paper = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), size / 6)
    paper = cv2.resize(paper, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(light * (PAPER_LEVEL / np.maximum(paper, 1)), 0, 255).astype(np.uint8)


def _planes(image: np.ndarray, config: TargetConfig) -> _Planes:
    if image.ndim != 3 or image.shape[2] != 3:
        raise DetectionError("the target needs a colour (BGR) picture: blue ink is found by colour")
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0]
    speckle = round(config.speckle_fraction * min(light.shape)) | 1
    if speckle >= 3:
        light = cv2.medianBlur(light, speckle)
    if config.background_fraction > 0:
        light = _level_light(light, config.background_fraction)
    light = cv2.GaussianBlur(light, (5, 5), 0)
    _, dark = cv2.threshold(light, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    b = cv2.GaussianBlur(lab[:, :, 2], (3, 3), 0).astype(np.float32)
    printed = dark > 0
    if printed.all() or not printed.any():
        raise DetectionError("no contrast in the picture (all paper or all dark)")
    # Bluer than both, so neither a slightly blue paper (brighteners) nor a
    # slightly blue black counts as ink.
    reference = min(float(np.median(b[~printed])), float(np.median(b[printed])))
    blueness = reference - b
    dark[blueness > config.ink_min_blue] = 0
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return _Planes(light, dark, blueness)


# ---- ring or dot --------------------------------------------------------------
def _ellipse_distance(points: np.ndarray, ellipse: tuple) -> np.ndarray:
    """Approximate signed distance (px) of points from a near-circular ellipse."""
    (cx, cy), (w, h), angle = ellipse
    t = math.radians(angle)
    dx, dy = points[:, 0] - cx, points[:, 1] - cy
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    rho = np.hypot(u / (w / 2), v / (h / 2))
    return np.hypot(u, v) * (1 - 1 / np.maximum(rho, 1e-9))


def _fit_round(contour: np.ndarray) -> tuple[tuple, float, float] | None:
    """Ellipse fitted to an outline, dropping points far off it (ink, dirt).
    None when the outline is not a printed circle."""
    points = contour.reshape(-1, 2).astype(np.float32)
    keep = np.ones(len(points), bool)
    for _ in range(4):
        if keep.sum() < 20:
            return None
        ellipse = cv2.fitEllipse(points[keep])
        if not min(ellipse[1]) > 0:  # also catches nan
            return None
        distance = _ellipse_distance(points, ellipse)
        rms = float(np.sqrt(np.mean(distance[keep] ** 2)))
        new_keep = np.abs(distance) <= max(1.5, 3 * rms)
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    else:
        if keep.sum() < 20:
            return None
        ellipse = cv2.fitEllipse(points[keep])
        if not min(ellipse[1]) > 0:
            return None
        rms = float(np.sqrt(np.mean(_ellipse_distance(points[keep], ellipse) ** 2)))
    (w, h) = ellipse[1]
    if (
        min(w, h) / max(w, h) < MIN_ROUNDNESS
        or rms > MAX_FIT_RMS_FRACTION * (w + h) / 4
        or keep.mean() < MIN_INLIER_FRACTION
    ):
        return None
    return ellipse, rms, float(keep.mean())


def detect_ring(
    image: np.ndarray, config: TargetConfig | None = None, planes: _Planes | None = None
) -> Ring:
    """The ring or solid dot nearest the image centre; raises DetectionError."""
    config = config or TargetConfig()
    planes = planes or _planes(image, config)
    height, width = planes.dark.shape
    short = min(height, width)
    d_min = config.min_diameter_fraction * short
    d_max = config.max_diameter_fraction * short
    contours, hierarchy = cv2.findContours(planes.dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    found: list[Ring] = []
    links = hierarchy[0] if hierarchy is not None else []
    for i, contour in enumerate(contours):
        if links[i][3] != -1 or len(contour) < 20:
            continue  # a hole outline, or a speck
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 0 or y <= 0 or x + w >= width or y + h >= height:
            continue  # cut by the picture edge: its centre would be off
        if not d_min <= (w + h) / 2 <= d_max:
            continue
        fit = _fit_round(contour)
        if fit is None:
            continue
        outer, rms, inliers = fit
        found.append(Ring(
            x=outer[0][0], y=outer[0][1], outer=outer,
            inner=_inner_edge(contours, links, i, outer),
            fit_rms_px=rms, inlier_fraction=inliers,
        ))
    if not found:
        raise DetectionError(
            f"no printed ring or dot {d_min:.0f}-{d_max:.0f} px across fully inside the picture"
        )
    cx, cy = (width - 1) / 2, (height - 1) / 2
    return min(found, key=lambda ring: math.hypot(ring.x - cx, ring.y - cy))


def _inner_edge(contours, links, parent: int, outer: tuple) -> tuple | None:
    """The round hole of a ring, concentric with its outer edge."""
    radius = sum(outer[1]) / 4
    best, best_area = None, 0.0
    child = links[parent][2]
    while child != -1:
        area = cv2.contourArea(contours[child])
        if area > best_area and len(contours[child]) >= 20:
            fit = _fit_round(contours[child])
            if fit is not None:
                ellipse = fit[0]
                inner_radius = sum(ellipse[1]) / 4
                if (
                    math.dist(ellipse[0], outer[0]) < 0.1 * radius
                    and 0.2 * radius < inner_radius < 0.95 * radius
                ):
                    best, best_area = ellipse, area
        child = links[child][0]
    return best


# ---- ink mark -----------------------------------------------------------------
def _quarter_turn_centre(weight: np.ndarray) -> tuple[float, float, float]:
    """Point (x, y) in window pixels about which a square weight image best
    matches itself turned 90 degrees, and how well (0..1)."""
    n = weight.shape[0]
    turned = np.rot90(weight)
    size = cv2.getOptimalDFTSize(2 * n)  # zero padding: no wrap-around
    spectrum = np.fft.rfft2(weight, (size, size)) * np.conj(np.fft.rfft2(turned, (size, size)))
    # corr[v] = sum_p weight(p) * turned(p - v)
    corr = np.fft.irfft2(spectrum, (size, size))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)

    def vertex(before: float, peak: float, after: float) -> float:
        curve = before - 2 * peak + after
        return 0.0 if curve >= 0 else 0.5 * (before - after) / curve

    sx = ix + vertex(corr[iy, (ix - 1) % size], corr[iy, ix], corr[iy, (ix + 1) % size])
    sy = iy + vertex(corr[(iy - 1) % size, ix], corr[iy, ix], corr[(iy + 1) % size, ix])
    vx = sx - size if sx > size / 2 else sx
    vy = sy - size if sy > size / 2 else sy
    # np.rot90 maps window offset p (from the centre o) to R p, R = [[0, -1], [1, 0]].
    # Ink unchanged by a quarter turn about c matches at shift v = (I - R^-1) c,
    # so c = 0.5 * [[1, 1], [-1, 1]] v.
    o = (n - 1) / 2
    energy = float(np.sum(weight * weight))
    match = float(corr[iy, ix]) / energy if energy > 0 else 0.0
    return o + 0.5 * (vx + vy), o + 0.5 * (vy - vx), match


def detect_ink_mark(
    image: np.ndarray,
    config: TargetConfig | None = None,
    planes: _Planes | None = None,
    centre: tuple[float, float] | None = None,
) -> InkMark:
    """Crossing of the two blue presses; raises DetectionError without ink.
    With centre (the ring's), reach_px tells how far the ink goes from it."""
    config = config or TargetConfig()
    planes = planes or _planes(image, config)
    try:
        return _mark_centre(planes.blueness, config.ink_min_blue, config, centre)
    except DetectionError as exc:
        raise DetectionError(
            f"no blue ink mark (Lab b at least {config.ink_min_blue:g} below the paper,"
            f" {config.ink_min_area_px} px or more)"
        ) from exc


def detect_dark_mark(ring: Ring, planes: _Planes, config: TargetConfig) -> InkMark:
    """The mark as whatever is darker than the paper in the blank inside the
    ring: ink too pale to count as blue. Raises DetectionError without one."""
    if ring.inner is None:
        raise DetectionError("a solid dot has no blank inside to look for a mark")
    (cx, cy), (w, h), angle = ring.inner
    # Stay clear of the blurred edge of the print.
    edge = max(6.0, 0.08 * min(w, h))
    if min(w, h) <= 2 * edge:
        raise DetectionError("the blank inside the ring is too small")
    blank = np.zeros(planes.light.shape, np.uint8)
    cv2.ellipse(blank, ((cx, cy), (w - edge, h - edge), angle), 1, -1)
    inside = blank > 0
    # The brighter half is paper even when the mark covers a good part.
    values = planes.light[inside]
    paper = float(np.median(values[values >= np.median(values)]))
    darkness = np.where(inside, paper - planes.light.astype(np.float32), 0)
    return _mark_centre(darkness, config.ink_min_dark, config, (ring.x, ring.y))


def _mark_centre(
    strength: np.ndarray, minimum: float, config: TargetConfig,
    centre: tuple[float, float] | None,
) -> InkMark:
    """The mark in a picture of ink strength: ink is above minimum."""
    mask = cv2.morphologyEx(
        (strength > minimum).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    big = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= config.ink_min_area_px]
    if not big:
        raise DetectionError("no ink mark")
    # The mark: the largest patch of ink, and pieces near it (a broken line).
    main = max(big, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    reach = 1.5 * max(stats[main, cv2.CC_STAT_WIDTH], stats[main, cv2.CC_STAT_HEIGHT])
    group = [i for i in big if math.dist(centroids[i], centroids[main]) <= reach]
    member = np.isin(labels, group)
    ys, xs = np.nonzero(member)
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1

    # Soft weights: line edges count partly, which helps the sub-pixel match.
    low = minimum / 2
    strong = max(float(np.percentile(strength[member], 90)), low + 1)
    near = cv2.dilate(member.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    weight = np.clip((strength - low) / (strong - low), 0, 1) * near

    # Square window centred on the mark; outside the picture counts as no ink.
    half = math.ceil(max(x1 - x0, y1 - y0) / 2) + INK_WINDOW_MARGIN_PX
    left, top = (x0 + x1) // 2 - half, (y0 + y1) // 2 - half
    window = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
    height, width = strength.shape
    sx0, sy0 = max(left, 0), max(top, 0)
    sx1, sy1 = min(left + window.shape[1], width), min(top + window.shape[0], height)
    window[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = weight[sy0:sy1, sx0:sx1]
    window = cv2.GaussianBlur(window, (0, 0), INK_SMOOTH_SIGMA_PX)
    cx, cy, match = _quarter_turn_centre(window)
    reach = None
    if centre is not None:
        reach = float(np.sqrt(np.max((xs - centre[0]) ** 2 + (ys - centre[1]) ** 2)))
    return InkMark(
        x=left + cx, y=top + cy, turn_match=match, area_px=int(member.sum()),
        box=(x0, y0, x1, y1), reach_px=reach,
    )


def analyse_target(image: np.ndarray, config: TargetConfig | None = None) -> TargetResult:
    """Ring (required) and ink mark (None when there is no ink)."""
    config = config or TargetConfig()
    planes = _planes(image, config)
    ring = detect_ring(image, config, planes)
    try:
        mark = detect_ink_mark(image, config, planes, centre=(ring.x, ring.y))
    except DetectionError:
        try:
            mark = detect_dark_mark(ring, planes, config)
        except DetectionError:
            return TargetResult(ring, None, ())
    warnings = []
    if mark.turn_match < config.ink_min_turn_match:
        warnings.append(
            f"ink turn match {mark.turn_match:.2f} < {config.ink_min_turn_match:g}: pressed"
            " only once, or the 0 and 90 degree presses do not share a centre"
            " (tip off the turning axis, or the paper moved)"
        )
    height, width = planes.dark.shape
    x0, y0, x1, y1 = mark.box
    if x0 <= 0 or y0 <= 0 or x1 >= width or y1 >= height:
        warnings.append("the ink mark touches the picture edge: part of it is missing")
    # Ink pixels next to the black: the part pressed on the print is hidden.
    if ring.inner is not None and mark.reach_px >= 0.9 * ring.inner_diameter_px / 2:
        warnings.append(
            "the ink mark reaches the black ring, where ink does not show:"
            " the crossing may be off"
        )
    return TargetResult(ring, mark, tuple(warnings))


# ---- report -------------------------------------------------------------------
def offset_um(result: TargetResult, calibration: Calibration) -> tuple[float, float] | None:
    """Crossing minus ring centre in um along image x / y; None if uncalibrated."""
    offset = result.offset_px
    if offset is None or not calibration.calibrated:
        return None
    return offset[0] * calibration.mm_per_pixel_x * 1000, offset[1] * calibration.mm_per_pixel_y * 1000


def describe(result: TargetResult, calibration: Calibration | None = None) -> list[str]:
    ring, mark = result.ring, result.mark
    size = f"outer {ring.outer_diameter_px:.1f} px"
    if ring.inner is not None:
        size += f", inner {ring.inner_diameter_px:.1f} px"
    lines = [f"{ring.kind} centre A px=({ring.x:.2f}, {ring.y:.2f})  {size}"]
    if mark is None:
        lines.append("no ink mark")
    else:
        lines.append(
            f"ink crossing B px=({mark.x:.2f}, {mark.y:.2f})  turn match {mark.turn_match:.2f}"
        )
        dx, dy = result.offset_px
        text = f"B - A = ({dx:+.2f}, {dy:+.2f}) px"
        um = offset_um(result, calibration) if calibration is not None else None
        if um is not None:
            text += f" = ({um[0]:+.1f}, {um[1]:+.1f}) um, {math.hypot(*um):.1f} um"
        lines.append(text + "  (image x right, y down)")
    lines.extend(f"WARNING: {warning}" for warning in result.warnings)
    return lines


def _cross(image: np.ndarray, x: float, y: float, color, size: int, thickness: int) -> None:
    # Drawn with 4 fractional bits, so the centre is placed to 1/16 px.
    s = 16
    cx, cy = round(x * s), round(y * s)
    for dx, dy in ((size, 0), (0, size)):
        cv2.line(image, (cx - dx * s, cy - dy * s), (cx + dx * s, cy + dy * s), color,
                 thickness, cv2.LINE_AA, 4)


def annotate_target(
    image: np.ndarray, result: TargetResult, calibration: Calibration | None = None
) -> np.ndarray:
    """Ring edges, centre A (red), ink crossing B (magenta), a zoomed inset and
    the numbers."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    height, width = out.shape[:2]
    unit = max(height, width) / 1000
    thick = max(1, round(2 * unit))
    ring, mark = result.ring, result.mark
    for ellipse in (ring.outer, ring.inner):
        if ellipse is not None:
            cv2.ellipse(out, ellipse, _GREEN, thick, cv2.LINE_AA)
    _cross(out, ring.x, ring.y, _RED, round(30 * unit), thick)
    if mark is not None:
        x0, y0, x1, y1 = mark.box
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), _BLUE, max(1, thick // 2))
        _cross(out, mark.x, mark.y, _BLUE, round(30 * unit), thick)

    # Zoomed inset around A and B, top-left.
    centre = (ring.x, ring.y) if mark is None else ((ring.x + mark.x) / 2, (ring.y + mark.y) / 2)
    gap = 0.0 if mark is None else math.dist((ring.x, ring.y), (mark.x, mark.y))
    half = int(min(max(40, 1.5 * gap + 25), min(height, width) / 4))
    left, top = round(centre[0]) - half, round(centre[1]) - half
    side = round(min(height, width) * 0.4)
    zoom = side / (2 * half)
    crop = np.zeros((2 * half, 2 * half, 3), np.uint8)
    sx0, sy0 = max(left, 0), max(top, 0)
    sx1, sy1 = min(left + 2 * half, width), min(top + 2 * half, height)
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 - top:sy1 - top, sx0 - left:sx1 - left] = image_bgr(image)[sy0:sy1, sx0:sx1]
    inset = cv2.resize(crop, (side, side), interpolation=cv2.INTER_CUBIC)

    def to_inset(x: float, y: float) -> tuple[float, float]:
        return (x - left + 0.5) * zoom - 0.5, (y - top + 0.5) * zoom - 0.5

    _cross(inset, *to_inset(ring.x, ring.y), _RED, side, max(1, thick // 2))
    if mark is not None:
        _cross(inset, *to_inset(mark.x, mark.y), _BLUE, side, max(1, thick // 2))
    border = max(2, thick)
    pad = max(round(10 * unit), border)
    out[pad - border:pad + side + border, pad - border:pad + side + border] = _WHITE
    out[pad:pad + side, pad:pad + side] = inset
    font = 0.6 * unit
    _label(out, f"x{zoom:.1f}", pad + round(8 * unit), pad + round(28 * unit), font, thick)
    lines = describe(result, calibration)
    y = height - pad - round(34 * unit) * (len(lines) - 1)
    for line in lines:
        _label(out, line, pad, y, font, thick)
        y += round(34 * unit)
    return out


def _label(image: np.ndarray, text: str, x: int, y: int, font: float, thick: int) -> None:
    # Dark text with a white outline: readable on paper and on black print.
    for color, weight in ((_WHITE, thick * 3), ((30, 30, 30), thick)):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font, color, weight,
                    cv2.LINE_AA)


def image_bgr(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


# ---- command line -------------------------------------------------------------
CSV_FIELDS = (
    "file", "target", "ring_x_px", "ring_y_px", "outer_diameter_px", "inner_diameter_px",
    "mark_x_px", "mark_y_px", "turn_match", "dx_px", "dy_px", "dx_um", "dy_um", "warnings",
)


def result_row(name: str, result: TargetResult, calibration: Calibration) -> dict[str, str]:
    def text(value: float | None, digits: int) -> str:
        return "" if value is None else f"{value:.{digits}f}"

    ring, mark, offset = result.ring, result.mark, result.offset_px
    um = offset_um(result, calibration)
    return {
        "file": name, "target": ring.kind,
        "ring_x_px": text(ring.x, 3), "ring_y_px": text(ring.y, 3),
        "outer_diameter_px": text(ring.outer_diameter_px, 2),
        "inner_diameter_px": text(ring.inner_diameter_px, 2),
        "mark_x_px": text(None if mark is None else mark.x, 3),
        "mark_y_px": text(None if mark is None else mark.y, 3),
        "turn_match": text(None if mark is None else mark.turn_match, 3),
        "dx_px": text(None if offset is None else offset[0], 3),
        "dy_px": text(None if offset is None else offset[1], 3),
        "dx_um": text(None if um is None else um[0], 1),
        "dy_um": text(None if um is None else um[1], 1),
        "warnings": " | ".join(result.warnings),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )
    parser.add_argument("input", type=Path, help="a picture, or a folder of pictures")
    parser.add_argument("--output", type=Path, default=Path("results_target"))
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="configs/config.json")
    args = parser.parse_args(argv)
    if not args.input.exists():
        parser.error(f"input does not exist: {args.input}")
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(f"invalid config: {exc}")
    if args.input.is_file():
        paths = [args.input]
    else:
        paths = sorted(p for p in args.input.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        parser.error("no pictures")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, failed = [], 0
    for path in paths:
        try:
            image = read_image(path)
            result = analyse_target(image, config.target)
        except (DetectionError, ValueError) as exc:
            print(f"{path.name}: {exc}")
            failed += 1
            continue
        print(path.name)
        for line in describe(result, config.calibration):
            print(f"  {line}")
        write_image(
            args.output / f"{path.stem}_target.png",
            annotate_target(image, result, config.calibration),
        )
        rows.append(result_row(path.name, result, config.calibration))
    with (args.output / "target_results.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} of {len(paths)} picture(s) -> {args.output}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
