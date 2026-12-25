"""Settings in configs/config.json: PLC position unit and pose order, pixel
calibration, screw-hole detector parameters, camera, saved pictures, the
robot read during calibration and the printed calibration target (meaning
and tuning hints in README).

Missing keys take the defaults below. Unknown keys are rejected, so a typo
cannot be silently ignored.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "config.json"
DEFAULT_POSITION_UNIT_MM = 0.001


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require(checks: list[tuple[bool, str]]) -> None:
    errors = [message for ok, message in checks if not ok]
    if errors:
        raise ValueError("; ".join(errors))


def _is_optional_text(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() != "")


# Which hole goes to Pose[0] (pose 1), by its position in the image.
POSE1_SIDES = ("left", "right", "top", "bottom")
IMAGE_SAVE_MODES = ("none", "failed", "all")


@dataclass(frozen=True)
class PlcConfig:
    # VisionResult.Pose X/Y are INT counts of this many mm: at 0.01, 0.02 mm is sent as 2.
    position_unit_mm: float = DEFAULT_POSITION_UNIT_MM
    # Two holes: the one on this side of the image is Pose[0], the other Pose[1].
    # One hole: always Pose[0].
    pose1_side: str = "left"
    # False: act on CCDTrigger whatever the PLC's Equipment_status is. Tests only.
    wait_for_running: bool = True

    def __post_init__(self) -> None:
        _require([
            (_is_number(self.position_unit_mm) and self.position_unit_mm > 0,
             "plc.position_unit_mm must be > 0"),
            (self.pose1_side in POSE1_SIDES,
             f"plc.pose1_side must be one of {list(POSE1_SIDES)}"),
            (isinstance(self.wait_for_running, bool),
             "plc.wait_for_running must be true or false"),
        ])


@dataclass(frozen=True)
class CameraConfig:
    """Basler GigE camera (pypylon). null keeps the camera's own setting."""

    # null: the only camera found (the first one, with a warning, if several).
    serial_number: str | None = None
    # Load this set stored in the camera first: "Default" is the factory set, the
    # same start in every camera of a model; "UserSet1" one saved in pylon Viewer.
    user_set: str | None = None
    pixel_format: str | None = None  # e.g. "BayerRG8"; converted to BGR anyway
    exposure_us: float | None = None
    gain_db: float | None = None
    # BalanceRatio of red, green, blue, as pylon Viewer shows them.
    white_balance_rgb: list[float] | None = None
    grab_timeout_ms: int = 3000

    def __post_init__(self) -> None:
        _require([
            (_is_optional_text(self.serial_number), "camera.serial_number must be null or text"),
            (_is_optional_text(self.user_set), "camera.user_set must be null or text"),
            (_is_optional_text(self.pixel_format), "camera.pixel_format must be null or text"),
            (self.exposure_us is None or (_is_number(self.exposure_us) and self.exposure_us > 0),
             "camera.exposure_us must be null or > 0"),
            (self.gain_db is None or (_is_number(self.gain_db) and self.gain_db >= 0),
             "camera.gain_db must be null or >= 0"),
            (self.white_balance_rgb is None
             or (isinstance(self.white_balance_rgb, (list, tuple))
                 and len(self.white_balance_rgb) == 3
                 and all(_is_number(ratio) and ratio > 0 for ratio in self.white_balance_rgb)),
             "camera.white_balance_rgb must be null or 3 numbers > 0 (red, green, blue)"),
            (_is_int(self.grab_timeout_ms) and self.grab_timeout_ms >= 100,
             "camera.grab_timeout_ms must be an integer >= 100"),
        ])


@dataclass(frozen=True)
class ImageLogConfig:
    """Raw pictures kept by vision_runner.py, one folder per day."""

    save: str = "failed"  # none | failed (no usable result) | all
    directory: str = "captures"  # relative paths are under the project folder
    keep_days: int = 14

    def __post_init__(self) -> None:
        _require([
            (self.save in IMAGE_SAVE_MODES,
             f"images.save must be one of {list(IMAGE_SAVE_MODES)}"),
            (self.directory is not None and _is_optional_text(self.directory),
             "images.directory must be text"),
            (_is_int(self.keep_days) and self.keep_days >= 1,
             "images.keep_days must be an integer >= 1"),
        ])


@dataclass(frozen=True)
class Calibration:
    """Pixel -> mm: ((x - origin_x_px) * mm_per_pixel_x, (y - origin_y_px) * mm_per_pixel_y).

    Image axes are kept (x right, y down). mm_per_pixel null means not
    calibrated yet: converting then raises instead of sending pixels as mm.
    """

    mm_per_pixel_x: float | None = None
    mm_per_pixel_y: float | None = None
    origin_x_px: float = 0.0
    origin_y_px: float = 0.0

    def __post_init__(self) -> None:
        _require([
            *(
                (value is None or (_is_number(value) and value > 0),
                 f"calibration.{name} must be null or > 0")
                for name, value in (
                    ("mm_per_pixel_x", self.mm_per_pixel_x),
                    ("mm_per_pixel_y", self.mm_per_pixel_y),
                )
            ),
            ((self.mm_per_pixel_x is None) == (self.mm_per_pixel_y is None),
             "set both calibration.mm_per_pixel_x and mm_per_pixel_y, or neither"),
            (_is_number(self.origin_x_px) and _is_number(self.origin_y_px),
             "calibration.origin_x_px/origin_y_px must be numbers"),
        ])

    @property
    def calibrated(self) -> bool:
        return self.mm_per_pixel_x is not None

    def pixel_to_mm(self, x_px: float, y_px: float) -> tuple[float, float]:
        if not self.calibrated:
            raise ValueError("calibration.mm_per_pixel_x/y are not set in configs/config.json")
        return (
            (x_px - self.origin_x_px) * self.mm_per_pixel_x,
            (y_px - self.origin_y_px) * self.mm_per_pixel_y,
        )


@dataclass(frozen=True)
class DetectorConfig:
    """Tunable parameters of screw_hole_detector. Fractions are of the image's
    short side; ring_* fractions are of the gold-ring radius."""

    # At most this many holes are returned; fewer is normal (screw already in).
    max_holes: int = 2
    # Candidate search on the downscaled Lab b image.
    working_width: int = 1100
    min_radius_fraction: float = 0.085
    max_radius_fraction: float = 0.20
    # Gold inner edge: the result for white parts, the search region for black parts.
    gold_b_threshold: float = 130
    gold_min_contrast: float = 5
    gold_min_axis_ratio: float = 0.8
    # Granular silver ring (black parts only).
    ring_search_min: float = 0.45
    ring_search_max: float = 0.88
    ring_min_contrast_ratio: float = 2.0
    ring_min_contrast: float = 4.0
    ring_edge_threshold: float = 0.3
    ring_min_axis_ratio: float = 0.9
    ring_max_center_offset: float = 0.15
    # Final acceptance of each fitted edge.
    min_coverage: float = 0.60
    max_residual_px: float = 5.0

    def __post_init__(self) -> None:
        _require([
            (_is_int(self.max_holes) and 1 <= self.max_holes <= 2,
             "max_holes must be 1 or 2 (VisionResult has 2 Pose slots)"),
            (_is_int(self.working_width) and self.working_width >= 32,
             "working_width must be an integer >= 32"),
            (0 < self.min_radius_fraction < self.max_radius_fraction < 0.5,
             "need 0 < min_radius_fraction < max_radius_fraction < 0.5"),
            (0 < self.gold_b_threshold < 255, "gold_b_threshold must be in 0..255"),
            (self.gold_min_contrast >= 0, "gold_min_contrast must be >= 0"),
            (0 < self.gold_min_axis_ratio <= 1, "gold_min_axis_ratio must be in (0, 1]"),
            (0 < self.ring_search_min < self.ring_search_max < 1,
             "need 0 < ring_search_min < ring_search_max < 1"),
            (self.ring_min_contrast_ratio >= 1, "ring_min_contrast_ratio must be >= 1"),
            (self.ring_min_contrast >= 0, "ring_min_contrast must be >= 0"),
            (0 < self.ring_edge_threshold < 1, "ring_edge_threshold must be in (0, 1)"),
            (0 < self.ring_min_axis_ratio <= 1, "ring_min_axis_ratio must be in (0, 1]"),
            (self.ring_max_center_offset > 0, "ring_max_center_offset must be > 0"),
            (0 < self.min_coverage <= 1, "min_coverage must be in (0, 1]"),
            (self.max_residual_px > 0, "max_residual_px must be > 0"),
        ])


@dataclass(frozen=True)
class TargetConfig:
    """Printed calibration target (target_detector.py): the black ring or dot,
    and the blue ink mark the tool left inside the ring."""

    # Outer diameter of the ring or dot, as a fraction of the image short side.
    min_diameter_fraction: float = 0.03
    max_diameter_fraction: float = 0.9
    # White specks (gaps in the toner, paper fibres) up to about half this size
    # are filtered out, as a fraction of the image short side; 0 = off.
    speckle_fraction: float = 0.011
    # Uneven light is levelled over a window this large (fraction of the image
    # short side), which must be larger than a solid dot; 0 = off.
    background_fraction: float = 0.4
    # Ink: Lab b at least this much below the paper's (bluer than the paper).
    ink_min_blue: float = 12.0
    # No blue found: darker than the paper inside the ring by this much
    # (lightness, paper = 200).
    ink_min_dark: float = 15.0
    ink_min_area_px: int = 50
    # Share of the mark lying on itself when turned 90 deg about the found
    # centre. Lower: pressed only once, or the two presses do not share a centre.
    ink_min_turn_match: float = 0.6

    def __post_init__(self) -> None:
        _require([
            (_is_number(self.min_diameter_fraction) and _is_number(self.max_diameter_fraction)
             and 0 < self.min_diameter_fraction < self.max_diameter_fraction <= 1,
             "need 0 < target.min_diameter_fraction < target.max_diameter_fraction <= 1"),
            (_is_number(self.ink_min_blue) and self.ink_min_blue > 0,
             "target.ink_min_blue must be > 0"),
            (_is_number(self.speckle_fraction) and 0 <= self.speckle_fraction <= 0.05,
             "target.speckle_fraction must be in 0..0.05"),
            (_is_number(self.background_fraction) and 0 <= self.background_fraction <= 1,
             "target.background_fraction must be in 0..1"),
            (_is_number(self.ink_min_dark) and self.ink_min_dark > 0,
             "target.ink_min_dark must be > 0"),
            (_is_int(self.ink_min_area_px) and self.ink_min_area_px >= 1,
             "target.ink_min_area_px must be an integer >= 1"),
            (_is_number(self.ink_min_turn_match) and 0 <= self.ink_min_turn_match <= 1,
             "target.ink_min_turn_match must be in 0..1"),
        ])


RWS_COORDINATES = ("Base", "World", "Tool", "Wobj")
ROBOT_AXES = ("+X", "-X", "+Y", "-Y", "+Z", "-Z")


def robot_axis(name: str) -> tuple[int, float]:
    """'+X'..'-Z' -> (0, 1, 2 for X, Y, Z; sign +1.0 or -1.0)."""
    return "XYZ".index(name[1]), 1.0 if name[0] == "+" else -1.0


@dataclass(frozen=True)
class RobotConfig:
    """ABB controller read over Robot Web Services when calibration pictures
    are taken (robot_pose.py), and how the picture lies to the arm. The PLC
    loop never connects to the controller; it uses image_x/y_axis and
    tool_offset_mm only."""

    # null: no robot connection, positions are typed in.
    # http://<ip> for IRC5 (RobotWare 6), https://<ip> for OmniCore (RobotWare 7).
    rws_url: str | None = None
    username: str = "Default User"
    password: str = "robotics"
    mechunit: str = "ROB_1"
    tool: str = "tool0"
    wobj: str = "wobj0"
    coordinate: str = "Base"  # frame the position is given in
    verify_tls: bool = False  # controllers ship a self-signed certificate
    # Robot direction of the picture's right (image x) and down (image y):
    # moving the arm that way moves the view that way, so a hole in the
    # picture moves the opposite way. The third axis is the viewing direction.
    # calibration_gui.py compares the arm move with the camera along these.
    image_x_axis: str = "+X"
    image_y_axis: str = "+Y"
    # Robot X, Y, Z (mm) from the camera origin (calibration.origin_x/y_px)
    # at the picture pose to where the screw goes, as touch.txt suggests it:
    # screw = arm at the picture + camera along image_x/y_axis + this.
    # The PLC gets the last two along image_x/y_axis (VisionConfig.arm_move_mm).
    # Holds for the tool angles it was measured at: it turns with the tool.
    # null: no screw position is worked out and vision_runner.py does not start.
    tool_offset_mm: list[float] | None = None

    @property
    def image_axes(self) -> tuple[tuple[int, float], tuple[int, float]]:
        """robot_axis() of image x and of image y."""
        return robot_axis(self.image_x_axis), robot_axis(self.image_y_axis)

    def __post_init__(self) -> None:
        _require([
            (self.rws_url is None
             or (isinstance(self.rws_url, str)
                 and self.rws_url.lower().startswith(("http://", "https://"))),
             "robot.rws_url must be null or start with http:// or https://"),
            *(
                (isinstance(value, str) and value.strip() != "", f"robot.{name} must be text")
                for name, value in (
                    ("username", self.username),
                    ("password", self.password),
                    ("mechunit", self.mechunit),
                    ("tool", self.tool),
                    ("wobj", self.wobj),
                )
            ),
            (self.coordinate in RWS_COORDINATES,
             f"robot.coordinate must be one of {list(RWS_COORDINATES)}"),
            (isinstance(self.verify_tls, bool), "robot.verify_tls must be true or false"),
            (self.image_x_axis in ROBOT_AXES and self.image_y_axis in ROBOT_AXES,
             f"robot.image_x_axis/image_y_axis must be one of {list(ROBOT_AXES)}"),
            (str(self.image_x_axis)[-1:] != str(self.image_y_axis)[-1:],
             "robot.image_x_axis and image_y_axis must be different robot axes"),
            (self.tool_offset_mm is None
             or (isinstance(self.tool_offset_mm, (list, tuple))
                 and len(self.tool_offset_mm) == 3
                 and all(_is_number(value) and math.isfinite(value)
                         for value in self.tool_offset_mm)),
             "robot.tool_offset_mm must be null or 3 numbers (robot X, Y, Z in mm)"),
        ])


@dataclass(frozen=True)
class VisionConfig:
    plc: PlcConfig = field(default_factory=PlcConfig)
    calibration: Calibration = field(default_factory=Calibration)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    images: ImageLogConfig = field(default_factory=ImageLogConfig)
    robot: RobotConfig = field(default_factory=RobotConfig)
    target: TargetConfig = field(default_factory=TargetConfig)

    def arm_move_mm(self, x_px: float, y_px: float) -> tuple[float, float]:
        """How far the arm has to move from the picture pose to screw at this
        pixel: along the robot axis of image x, then of image y (mm, + is the
        robot's + direction). This is Pose X, Y of the PLC result; the move
        along the viewing axis (tool_offset_mm) is not part of it."""
        camera = self.calibration.pixel_to_mm(x_px, y_px)
        offset = self.robot.tool_offset_mm
        if offset is None:
            raise ValueError("robot.tool_offset_mm is not set in configs/config.json")
        x_mm, y_mm = (
            sign * value + offset[index]
            for (index, sign), value in zip(self.robot.image_axes, camera)
        )
        return x_mm, y_mm


_SECTIONS = {
    "plc": PlcConfig,
    "calibration": Calibration,
    "detector": DetectorConfig,
    "camera": CameraConfig,
    "images": ImageLogConfig,
    "robot": RobotConfig,
    "target": TargetConfig,
}


def load_config(path: str | Path = CONFIG_PATH) -> VisionConfig:
    config_path = Path(path)
    # utf-8-sig: Windows Notepad may save the file with a BOM.
    with config_path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    unknown = sorted(set(data) - set(_SECTIONS))
    if unknown:
        raise ValueError(f"{config_path}: unknown sections {unknown}")

    sections = {}
    for name, cls in _SECTIONS.items():
        raw = data.get(name, {})
        if not isinstance(raw, dict):
            raise ValueError(f"{config_path}: {name} must be a JSON object")
        unknown = sorted(set(raw) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"{config_path}: unknown keys in {name}: {unknown}")
        try:
            sections[name] = cls(**raw)
        except TypeError as exc:  # e.g. a number written as a string
            raise ValueError(f"{config_path}: invalid value in {name}: {exc}") from exc
    return VisionConfig(**sections)
