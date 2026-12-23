"""Synthetic pictures of the printed target, for tests: a black ring (or dot)
on paper and blue zigzag presses turned about a known tool point."""

from __future__ import annotations

import math

import cv2
import numpy as np

PAPER = (228, 232, 235)  # BGR, slightly warm white
BLACK = (40, 40, 42)
INK = (170, 95, 45)  # blue ink
# Zigzag (lightning) line in units of its half length: a drill point's
# chisel edge, the same after a half turn.
ZIGZAG = ((-1.0, -0.15), (-0.35, -0.15), (0.35, 0.15), (1.0, 0.15))


def target_picture(
    size: tuple[int, int] = (800, 600),
    ring: tuple[float, float] = (400.3, 300.6),
    outer: float = 120,
    inner: float | None = 75,
    tool: tuple[float, float] | None = (406.7, 295.2),
    presses: tuple[float, ...] = (0, 90),
    angle: float = 17.0,
    half_length: float = 40,
    line: int = 6,
    paper: tuple[int, int, int] = PAPER,
    noise: float = 2.0,
    seed: int = 0,
    scale: int = 3,
    ink: tuple[int, int, int] = INK,
) -> np.ndarray:
    """BGR picture; ring/tool in picture pixels (pixel centres at integers).
    Drawn `scale` times larger and averaged down, so edges are sub-pixel exact."""
    width, height = size
    big = np.full((height * scale, width * scale, 3), paper, np.uint8)

    def point(x: float, y: float) -> tuple[int, int]:  # 4 fractional bits
        return (
            round((x * scale + (scale - 1) / 2) * 16),
            round((y * scale + (scale - 1) / 2) * 16),
        )

    cv2.circle(big, point(*ring), round(outer * scale * 16), BLACK, -1, cv2.LINE_8, 4)
    if inner is not None:
        cv2.circle(big, point(*ring), round(inner * scale * 16), paper, -1, cv2.LINE_8, 4)
    if tool is not None:
        # Ink darkens what is under it: blue on paper, still black on the print.
        layer = np.full_like(big, 255)
        for press in presses:
            turn = math.radians(angle + press)
            c, s = math.cos(turn), math.sin(turn)
            points = [
                point(tool[0] + half_length * (c * x - s * y), tool[1] + half_length * (s * x + c * y))
                for x, y in ZIGZAG
            ]
            cv2.polylines(layer, [np.array(points, np.int32)], False, ink, line * scale, cv2.LINE_8, 4)
        big = np.minimum(big, layer)
    small = cv2.resize(big, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)
    small += np.random.default_rng(seed).normal(0, noise, small.shape)
    return np.clip(small, 0, 255).astype(np.uint8)


def with_specks(image: np.ndarray, count: int = 2500, seed: int = 0) -> np.ndarray:
    """Small bright specks everywhere, as gaps in the toner and paper fibres
    show up in real pictures."""
    out = image.copy()
    height, width = out.shape[:2]
    rng = np.random.default_rng(seed)
    for x, y in zip(rng.integers(0, width, count), rng.integers(0, height, count)):
        cv2.circle(out, (int(x), int(y)), 1, PAPER, -1)
    return out


def spot_lit(image: np.ndarray, centre: tuple[float, float], radius: float,
             outside: float = 0.45, haze: float = 60) -> np.ndarray:
    """Light only around centre: paper farther out gets as dark as the print
    in the middle. haze lifts the black, as stray light does."""
    height, width = image.shape[:2]
    yy, xx = np.mgrid[:height, :width]
    away = np.hypot(xx - centre[0], yy - centre[1]) / radius
    light = outside + (1 - outside) / (1 + np.exp((away - 1) * 8))
    lit = (haze + image.astype(np.float32) * (1 - haze / 255)) * light[:, :, None]
    return np.clip(lit, 0, 255).astype(np.uint8)
