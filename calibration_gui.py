"""Calibration window: live picture, the screw holes in each shot, and how far
the arm then moved to reach a hole compared with where the camera put it.

Left: live camera picture with a cross at the picture centre. Right: the last
shot with the holes drawn in. Enter or the button takes a shot. Every shot
where a hole was found is saved exactly like calibration_capture.py does
(picture, annotated picture, one row of samples.csv), so
calibration_capture.py --fit reads it.

Then jog the arm until the screwdriver is on the hole and press Space or the
record button. The arm position is read again (twice: it must stand still)
and compared with the shot, along the robot axes of the picture
(robot.image_x_axis / image_y_axis):

  arm move    arm position now - arm position at the shot (mm)
  camera      the hole in mm in the picture (calibration, image axes),
              turned into a move along those robot axes
  difference  arm move - camera

When the axes and the scale are right, the difference is the same for every
hole: the offset from the camera origin to the tool. Each record is one row
of touch.csv next to samples.csv; touch.txt shows the same for Notepad.

With robot.tool_offset_mm set (touch.txt suggests it), each hole also gets
the position to screw at: arm at the shot + camera along those axes +
tool_offset_mm, with the tool angles of the shot. While the arm is jogged
there by hand the window shows how far it still is; a record then also shows
actual - predicted. The PLC gets the same move, without the viewing axis.

With --target the printed ring/dot centre is found instead of the screw holes,
with the ink mark and B - A, as calibration_capture.py --target does.

Robot position: read from the controller when robot.rws_url is set in
configs/config.json; otherwise X Y [Z EZ EY EX] can be typed in.

Close pylon Viewer first: only one program can use the camera.

  python calibration_gui.py [--target] [--output results_calibration]
  python calibration_gui.py --report <folder>   touch.txt again from touch.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from basler_camera import BaslerCamera, CameraError
from calibration_capture import (
    MAX_ANGLE_SPREAD_DEG,
    RobotMoved,
    SampleFolder,
    parse_typed_pose,
    picture_with_pose,
    pose_values,
    still_pose,
    turn_deg,
)
from robot_pose import AbbRwsReader, RobotPose, RobotPoseError
from screw_hole_detector import DetectionError, Hole, annotate, detect_holes, order_holes
from target_detector import TargetResult, analyse_target, annotate_target, offset_um
from vision_config import CONFIG_PATH, Calibration, VisionConfig, load_config
from vision_cycle import setup_logging

LOGGER = logging.getLogger("calibration_gui")
CAMERA_RETRY_S = 2.0
ROBOT_POLL_S = 0.5
ROBOT_RETRY_S = 5.0  # after a failed read, which can take seconds to time out
SETTINGS_POLL_S = 2.0
TOUCH_PAUSE_S = 0.2  # between the two readings that show the arm stands still
ARRIVED_MM = 0.01  # closer than this to the screw position on every axis: there
UI_POLL_MS = 40
_CROSS = (0, 200, 255)

TOUCH_CSV = "touch.csv"
TOUCH_TXT = "touch.txt"  # the same records laid out for Notepad
TOUCH_FIELDS = (
    "sample", "time", "hole", "hole_x_px", "hole_y_px", "camera_x_mm", "camera_y_mm",
    "image_x_axis", "image_y_axis",
    "shot_x", "shot_y", "shot_z", "shot_ez", "shot_ey", "shot_ex",
    "arm_x", "arm_y", "arm_z", "arm_ez", "arm_ey", "arm_ex",
    "move_x", "move_y", "move_z", "expect_x", "expect_y", "expect_z",
    "diff_x", "diff_y", "diff_z",
    "target_x", "target_y", "target_z", "miss_x", "miss_y", "miss_z",
)
_POSE_KEYS = ("x", "y", "z", "ez", "ey", "ex")
AXIS_NAMES = "XYZ"
Axes = tuple[tuple[int, float], tuple[int, float]]  # RobotConfig.image_axes


# ---- without a window (unit tested) ---------------------------------------------
@dataclass(frozen=True)
class Shot:
    image: np.ndarray  # what to show: annotated, or the plain picture when nothing was found
    holes: list[Hole]  # in pose order (plc.pose1_side); on the target: the circle centre
    pose: list[float | None]
    number: int | None  # sample number; None when not saved
    error: str = ""
    target: TargetResult | None = None  # the ring and ink mark, on the target only
    on_target: bool = False


def take_shot(
    camera: Any,
    read_pose: Callable[[], RobotPose | None],
    typed: Sequence[float | None] | None,
    folder: SampleFolder,
    config: VisionConfig,
    target: bool = False,
) -> Shot:
    """One picture with the robot position, analysed and saved: the screw
    holes, or with target the printed circle. The typed position is used when
    the robot gives none. Raises CameraError, RobotMoved."""
    image, read = picture_with_pose(camera, read_pose)
    pose = pose_values(read) if read is not None else list(typed or [None] * 6)
    try:
        if target:
            result = analyse_target(image, config.target)
        else:
            holes = order_holes(detect_holes(image, config.detector), config.plc.pose1_side)
    except (DetectionError, cv2.error) as exc:
        return Shot(image, [], pose, None, str(exc), on_target=target)
    if target:
        holes = [result.ring.as_hole()]
        annotated = annotate_target(image, result, config.calibration)
        number = folder.add(image, pose, holes, result.mark, annotated)
        return Shot(annotated, holes, pose, number, target=result, on_target=True)
    annotated = annotate(image, holes)
    number = folder.add(image, pose, holes, annotated=annotated, annotated_suffix="holes")
    return Shot(annotated, holes, pose, number)


def camera_mm(hole: Hole, calibration: Calibration) -> tuple[float, float] | None:
    """The hole in mm along the image axes; None before calibration."""
    return calibration.pixel_to_mm(hole.x, hole.y) if calibration.calibrated else None


def to_robot(camera: Sequence[float] | None, axes: Axes) -> tuple[float, float] | None:
    """Camera mm (image x, y) -> the same move along the robot axes of image x
    and image y: how far the arm moves to bring that point where the camera
    origin was (the tool offset left out)."""
    if camera is None:
        return None
    return (axes[0][1] * camera[0], axes[1][1] * camera[1])


def screw_target(pose: Sequence[float | None], hole: Hole,
                 config: VisionConfig) -> list[float] | None:
    """Where to screw the hole seen from pose: X Y Z = arm at the picture +
    camera along image_x/y_axis + robot.tool_offset_mm; the tool angles of the
    picture. None without tool_offset_mm, calibration or the arm X Y Z."""
    offset = config.robot.tool_offset_mm
    if (offset is None or not config.calibration.calibrated
            or any(value is None for value in pose[:3])):
        return None
    target = [pose[index] + offset[index] for index in range(3)]
    for (index, _), move in zip(config.robot.image_axes, config.arm_move_mm(hole.x, hole.y)):
        target[index] = pose[index] + move  # what the PLC gets
    return target + list(pose[3:6])


def axis_names(axes: Axes) -> tuple[str, str]:
    return AXIS_NAMES[axes[0][0]], AXIS_NAMES[axes[1][0]]


def xy_text(values: Sequence[float] | None, signed: bool = False) -> str:
    if values is None:
        return "—"
    spec = "+.3f" if signed else ".3f"
    return f"{values[0]:{spec}}, {values[1]:{spec}}"


def shot_lines(shot: Shot, size: tuple[int, int], config: VisionConfig) -> list[str]:
    """The result in words; size = (width, height) of the picture."""
    if not shot.holes:
        return [f"找不到{'圓' if shot.on_target else '孔'}，這張沒有存。", shot.error]
    if shot.target is not None:
        return _target_lines(shot.target, size, config.calibration)
    calibration, axes = config.calibration, config.robot.image_axes
    first, second = axis_names(axes)
    lines = []
    for number, hole in enumerate(shot.holes, 1):
        lines.append(f"孔 {number}   x = {hole.x:.2f}   y = {hole.y:.2f} px   "
                     f"直徑 {(hole.diameter_major + hole.diameter_minor) / 2:.0f} px")
        mm = camera_mm(hole, calibration)
        if mm is not None:
            move = to_robot(mm, axes)
            lines.append(f"        相機座標   x = {mm[0]:.3f}   y = {mm[1]:.3f} mm"
                         f"   → 手臂 Δ{first} {move[0]:+.3f}   Δ{second} {move[1]:+.3f}")
        target = screw_target(shot.pose, hole, config)
        if target is not None:
            lines.append(f"        要鎖的座標   {xyz_text(target)}")
    if not calibration.calibrated:
        lines.append("calibration 沒有設定 mm_per_pixel，算不出相機座標（mm）")
    elif config.robot.tool_offset_mm is None:
        lines.append("沒有設定 robot.tool_offset_mm，算不出要鎖的座標")
    return lines


def xyz_text(values: Sequence[float], signed: bool = False) -> str:
    spec = "+.3f" if signed else ".3f"
    return "   ".join(f"{name} = {value:{spec}}" for name, value in zip(AXIS_NAMES, values)) + " mm"


def _target_lines(result: TargetResult, size: tuple[int, int],
                  calibration: Calibration) -> list[str]:
    ring, mark = result.ring, result.mark
    lines = [f"圓心 A   x = {ring.x:.2f}   y = {ring.y:.2f} px"]
    dx, dy = ring.x - (size[0] - 1) / 2, ring.y - (size[1] - 1) / 2
    text = f"離畫面中心   {dx:+.1f}, {dy:+.1f} px"
    if calibration.calibrated:
        x_mm, y_mm = calibration.pixel_to_mm(ring.x, ring.y)
        lines.append(f"換算   X = {x_mm:.4f}   Y = {y_mm:.4f} mm")
        text += (f"  =  {dx * calibration.mm_per_pixel_x:+.3f},"
                 f" {dy * calibration.mm_per_pixel_y:+.3f} mm")
    lines.append(text)
    text = f"外徑 {ring.outer_diameter_px:.1f} px"
    if ring.inner is not None:
        text += f"   內徑 {ring.inner_diameter_px:.1f} px"
    lines.append(text)
    if mark is None:
        lines.append("沒有打點印子")
        return lines
    lines.append(f"印子 B   x = {mark.x:.2f}   y = {mark.y:.2f} px   吻合度 {mark.turn_match:.2f}")
    text = "B − A   {:+.2f}, {:+.2f} px".format(*result.offset_px)
    um = offset_um(result, calibration)
    if um is not None:
        text += f"  =  {um[0]:+.1f}, {um[1]:+.1f} µm（距離 {math.hypot(*um):.1f} µm）"
    lines.append(text)
    if result.warnings:
        lines.append("⚠ B 不可靠：")
        lines.extend(result.warnings)
    return lines


@dataclass(frozen=True)
class Touch:
    """The arm moved from where a shot was taken onto one of its holes."""

    sample: int
    hole_number: int  # 1 or 2, as in the shot
    hole: Hole
    camera_mm: tuple[float, float] | None  # image axes
    shot_pose: list[float | None]
    arm_pose: list[float | None]
    axes: Axes  # robot axis and sign of image x, image y
    target: list[float] | None = None  # screw_target() at the shot

    @property
    def miss_mm(self) -> list[float] | None:
        """Where the arm is - where the screw was worked out to be, X Y Z."""
        if self.target is None or any(value is None for value in self.arm_pose[:3]):
            return None
        return [self.arm_pose[index] - self.target[index] for index in range(3)]

    @property
    def miss_distance_mm(self) -> float | None:
        """Length of the miss in the picture plane (the viewing axis left out)."""
        miss = self.miss_mm
        return None if miss is None else math.hypot(*(miss[index] for index, _ in self.axes))

    def robot_move(self, index: int) -> float | None:
        """Arm position now - at the shot along robot X, Y or Z (0, 1, 2)."""
        before, after = self.shot_pose[index], self.arm_pose[index]
        return None if before is None or after is None else after - before

    @property
    def names(self) -> tuple[str, str]:
        return axis_names(self.axes)

    @property
    def depth_axis(self) -> int:
        """The robot axis along the viewing direction."""
        return ({0, 1, 2} - {index for index, _ in self.axes}).pop()

    @property
    def move_mm(self) -> tuple[float, float]:
        """Arm move along the robot axes of image x and image y."""
        return (self.robot_move(self.axes[0][0]), self.robot_move(self.axes[1][0]))

    @property
    def expected_mm(self) -> tuple[float, float] | None:
        """The camera position as a move along the same axes; None before calibration."""
        return to_robot(self.camera_mm, self.axes)

    @property
    def difference_mm(self) -> tuple[float, float] | None:
        """Arm move - camera; None before calibration."""
        expected = self.expected_mm
        if expected is None:
            return None
        move = self.move_mm
        return (move[0] - expected[0], move[1] - expected[1])

    @property
    def angle_change_deg(self) -> float | None:
        """How far the tool turned since the shot."""
        before, after = self.shot_pose[3:6], self.arm_pose[3:6]
        if None in before or None in after:
            return None
        return turn_deg(before, after)


def make_touch(shot: Shot, hole_number: int, arm_pose: Sequence[float | None],
               config: VisionConfig) -> Touch:
    """Raises ValueError, with the reason in words, when it cannot be compared."""
    if shot.number is None or not shot.holes:
        raise ValueError("先拍一張找到孔的照片")
    if not 1 <= hole_number <= len(shot.holes):
        raise ValueError(f"這張只找到 {len(shot.holes)} 個孔，沒有孔 {hole_number}")
    axes = config.robot.image_axes
    needed = [index for index, _ in axes]
    names = "、".join(axis_names(axes))
    if any(shot.pose[index] is None for index in needed):
        raise ValueError(f"拍照時沒有手臂 {names} 座標，無法比對")
    if any(arm_pose[index] is None for index in needed):
        raise ValueError(f"沒有手臂 {names} 座標")
    hole = shot.holes[hole_number - 1]
    return Touch(shot.number, hole_number, hole, camera_mm(hole, config.calibration),
                 list(shot.pose), list(arm_pose), axes, screw_target(shot.pose, hole, config))


def touch_row(touch: Touch) -> dict[str, str]:
    def text(value: float | None, digits: int) -> str:
        return "" if value is None else f"{value:.{digits}f}"

    # mm to 6 places: touch.txt rounds them to 3 the same way the window does.
    camera = touch.camera_mm or (None, None)
    row = {
        "sample": str(touch.sample),
        "time": datetime.now().isoformat(timespec="milliseconds"),
        "hole": str(touch.hole_number),
        "hole_x_px": text(touch.hole.x, 3),
        "hole_y_px": text(touch.hole.y, 3),
        "camera_x_mm": text(camera[0], 6),
        "camera_y_mm": text(camera[1], 6),
        "image_x_axis": f"{'+' if touch.axes[0][1] > 0 else '-'}{touch.names[0]}",
        "image_y_axis": f"{'+' if touch.axes[1][1] > 0 else '-'}{touch.names[1]}",
    }
    for prefix, pose in (("shot", touch.shot_pose), ("arm", touch.arm_pose)):
        for index, (key, value) in enumerate(zip(_POSE_KEYS, pose)):
            row[f"{prefix}_{key}"] = text(value, 6 if index < 3 else 4)
    for index, key in enumerate(_POSE_KEYS[:3]):
        row[f"move_{key}"] = text(touch.robot_move(index), 6)
        row[f"expect_{key}"] = row[f"diff_{key}"] = ""
    for (index, _), expected, difference in zip(
        touch.axes, touch.expected_mm or (None, None), touch.difference_mm or (None, None)
    ):
        row[f"expect_{_POSE_KEYS[index]}"] = text(expected, 6)
        row[f"diff_{_POSE_KEYS[index]}"] = text(difference, 6)
    target, miss = touch.target or [None] * 3, touch.miss_mm or [None] * 3
    for index, key in enumerate(_POSE_KEYS[:3]):
        row[f"target_{key}"] = text(target[index], 6)
        row[f"miss_{key}"] = text(miss[index], 6)
    return row


def append_touch(folder: str | Path, touch: Touch) -> Path:
    """One row of <folder>/touch.csv, which gets its header when new."""
    path = Path(folder) / TOUCH_CSV
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=TOUCH_FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(touch_row(touch))
    return path


# ---- touch.txt: touch.csv laid out for Notepad ----------------------------------
_WIDE_SPACE = "\u3000"  # as wide as a Chinese character in any font
_LABEL_CHARS = 5
_COLUMN = 11


def _label(text: str = "") -> str:
    """Chinese label padded to the same width on every line: the numbers
    after it line up even though Notepad's font is not monospaced for Chinese."""
    return text + _WIDE_SPACE * (_LABEL_CHARS - len(text))


def _number(row: dict[str, str], key: str) -> float | None:
    text = (row.get(key) or "").strip()
    return float(text) if text else None


def _columns(values: Sequence[float | None], signed: bool = False) -> str:
    spec = f">{'+' if signed else ''}{_COLUMN}.3f"
    return "".join(" " * _COLUMN if value is None else f"{value:{spec}}"
                   for value in values).rstrip()


def touch_report(rows: Sequence[dict[str, str]], folder: str | Path) -> str:
    """touch.csv rows as text: per record the arm at the shot and on the hole,
    the move, the camera and the difference, then the mean difference."""
    axes = rows[0].get("image_x_axis") or "+X", rows[0].get("image_y_axis") or "+Y"
    depth = ({"X", "Y", "Z"} - {axes[0][-1], axes[1][-1]}).pop()
    lines = [
        "手眼校正：起子移到孔上的手臂座標，和相機看到的孔比對",
        f"資料夾　{folder}",
        f"軸向　　影像往右 = 手臂 {axes[0]}，影像往下 = 手臂 {axes[1]}，"
        f"手臂 {depth} 是相機拍攝的方向（不比對）",
        "單位　　mm，角度是度",
        "手臂移動 = 移到孔上 − 拍照時；相機換算 = 相機座標換成手臂方向的移動量；",
        "差值 = 手臂移動 − 相機換算（軸向和 mm_per_pixel 都對時，每一筆都一樣）",
        "預測要鎖 = 拍照時手臂 + 相機換算 + robot.tool_offset_mm；實際減預測 = 移到孔上 − 預測要鎖",
        f"這個檔由 {TOUCH_CSV} 產生，每記錄一筆就重寫一次。",
    ]
    depth_index = "XYZ".index(depth)
    offsets, misses = [], []
    header = _label() + "".join(f"{name:>{_COLUMN}}" for name in ("X", "Y", "Z", "EZ", "EY", "EX"))
    differences = []
    for number, row in enumerate(rows, 1):
        sample = row.get("sample", "?")
        image = f"{int(sample):03d}.png" if sample.isdigit() else "?"
        time_text = (row.get("time") or "").replace("T", " ")[:19]
        lines += [
            "",
            "=" * 60,
            f"第 {number} 筆　{time_text}　照片 {image}　孔 {row.get('hole', '?')}",
            "=" * 60,
        ]
        hole = [_number(row, key) for key in ("hole_x_px", "hole_y_px")]
        camera = [_number(row, key) for key in ("camera_x_mm", "camera_y_mm")]
        if None not in hole:
            lines.append(f"{_label('孔在影像')}x = {hole[0]:.3f} px　y = {hole[1]:.3f} px")
        if None not in camera:
            lines.append(f"{_label('相機座標')}x = {camera[0]:.3f} mm　y = {camera[1]:.3f} mm"
                         "（影像軸向）")
        lines += [
            "",
            header,
            _label("拍照時手臂") + _columns([_number(row, f"shot_{key}") for key in _POSE_KEYS]),
            _label("移到孔上") + _columns([_number(row, f"arm_{key}") for key in _POSE_KEYS]),
            _label("手臂移動") + _columns([_number(row, f"move_{key}") for key in "xyz"], True),
            _label("相機換算") + _columns([_number(row, f"expect_{key}") for key in "xyz"], True),
            _label("差值") + _columns([_number(row, f"diff_{key}") for key in "xyz"], True),
        ]
        target = [_number(row, f"target_{key}") for key in "xyz"]
        miss = [_number(row, f"miss_{key}") for key in "xyz"]
        if None not in target:
            lines.append(_label("預測要鎖") + _columns(target))
        if None not in miss:
            lines.append(_label("實際減預測") + _columns(miss, True))
            misses.append(miss)
        # What tool_offset_mm would have made this one exact.
        offset = [_number(row, f"diff_{key}") for key in "xyz"]
        offset[depth_index] = _number(row, f"move_{depth.lower()}")
        if None not in offset:
            offsets.append(offset)
        before = [_number(row, f"shot_{key}") for key in ("ez", "ey", "ex")]
        after = [_number(row, f"arm_{key}") for key in ("ez", "ey", "ex")]
        if None not in before and None not in after:
            lines.append(f"{_label('工具轉動')}{turn_deg(before, after):.3f} 度")
        difference = [_number(row, f"diff_{key}") for key in "xyz"]
        if any(value is not None for value in difference):
            differences.append(difference)
    if differences:
        present = [k for k in range(3) if all(d[k] is not None for d in differences)]
        values = np.array([[d[k] for k in present] for d in differences])
        mean, spread = [None] * 3, [None] * 3
        for column, k in enumerate(present):
            mean[k] = float(values[:, column].mean())
            spread[k] = float(np.ptp(values[:, column]))
        lines += [
            "",
            "=" * 60,
            f"全部 {len(differences)} 筆",
            "=" * 60,
            _label() + "".join(f"{name:>{_COLUMN}}" for name in ("X", "Y", "Z")),
            _label("差值平均") + _columns(mean, True),
        ]
        if len(differences) >= 2:
            lines.append(_label("最大減最小") + _columns(spread))
        if misses:
            lines.append(_label("誤差平均") + _columns(np.mean(misses, axis=0).tolist(), True))
        if offsets:
            suggested = ", ".join(f"{value:.3f}" for value in np.mean(offsets, axis=0))
            lines += [
                "",
                f"建議 robot.tool_offset_mm = [{suggested}]",
                f"（{depth} 用手臂移動的平均，其餘兩軸用差值平均；"
                "誤差平均是用當時的 tool_offset_mm 預測的結果）",
            ]
    return "\n".join(lines) + "\n"


def write_touch_report(folder: str | Path) -> Path:
    """<folder>/touch.txt from <folder>/touch.csv."""
    folder = Path(folder)
    with (folder / TOUCH_CSV).open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"{folder / TOUCH_CSV} has no records")
    path = folder / TOUCH_TXT
    # BOM and CRLF: every Notepad opens it as UTF-8 with line breaks.
    with path.open("w", newline="\r\n", encoding="utf-8-sig") as file:
        file.write(touch_report(rows, folder))
    return path


def touch_job(
    read_pose: Callable[[], RobotPose | None],
    shot: Shot,
    hole_number: int,
    typed: Sequence[float | None] | None,
    folder: str | Path,
    config: VisionConfig,
    pause: Callable[[], None] = lambda: time.sleep(TOUCH_PAUSE_S),
) -> tuple[str, Any]:
    """Reads the arm, compares it with the shot and saves the row. Returns the
    event for the window: ("touch", Touch) or ("message", text)."""
    try:
        read = still_pose(read_pose, pause)
    except RobotMoved:
        return ("message", "手臂還在動，這筆沒有記錄，停穩後再按一次。")
    arm = pose_values(read) if read is not None else list(typed or [None] * 6)
    try:
        touch = make_touch(shot, hole_number, arm, config)
    except ValueError as exc:
        return ("message", f"沒有記錄：{exc}")
    try:
        append_touch(folder, touch)
        write_touch_report(folder)
    except OSError as exc:
        return ("message", f"{TOUCH_CSV} 或 {TOUCH_TXT} 寫不進去（是不是用 Excel 開著？）：{exc}")
    return ("touch", touch)


def touch_lines(touch: Touch, on_target: bool = False) -> list[str]:
    where = "圓心" if on_target else f"孔 {touch.hole_number}"
    first, second = touch.names
    text = "手臂移動   Δ{} = {:+.3f}   Δ{} = {:+.3f} mm".format(
        first, touch.move_mm[0], second, touch.move_mm[1])
    depth = touch.robot_move(touch.depth_axis)
    if depth is not None:
        text += f"   （Δ{AXIS_NAMES[touch.depth_axis]} = {depth:+.3f} mm）"
    lines = [
        f"手臂移到第 {touch.sample} 張的{where}",
        "拍照時手臂   " + pose_lines(touch.shot_pose)[0],
        "移到孔上       " + pose_lines(touch.arm_pose)[0],
        text,
    ]
    if touch.camera_mm is None:
        lines.append("相機座標   calibration 沒有設定 mm_per_pixel，無法比對")
    else:
        expected, difference = touch.expected_mm, touch.difference_mm
        lines.append("相機座標   x = {:.3f}   y = {:.3f} mm（影像軸向）".format(
            *touch.camera_mm))
        lines.append("換成手臂   Δ{} = {:+.3f}   Δ{} = {:+.3f} mm".format(
            first, expected[0], second, expected[1]))
        lines.append("差（手臂 − 相機）   Δ{} = {:+.3f}   Δ{} = {:+.3f} mm".format(
            first, difference[0], second, difference[1]))
    if touch.miss_mm is not None:
        lines.append(f"預測要鎖   {xyz_text(touch.target)}")
        lines.append(f"實際 − 預測   {xyz_text(touch.miss_mm, signed=True)}"
                     f"（{first}{second} 平面距離 {touch.miss_distance_mm:.3f} mm）")
    angle = touch.angle_change_deg
    if angle is not None and angle > MAX_ANGLE_SPREAD_DEG:
        lines.append(f"⚠ 工具角度和拍照時差了 {angle:.2f}°，差值包含轉動造成的位移")
    return lines


def remaining_text(shot: Shot, hole_number: int, arm_pose: Sequence[float | None],
                   config: VisionConfig, on_target: bool = False) -> str:
    """How far the arm still is from the screw position of one hole of the
    shot (empty when that cannot be worked out)."""
    target = screw_target(shot.pose, shot.holes[hole_number - 1], config)
    if target is None or any(value is None for value in arm_pose[:3]):
        return ""
    left = [target[index] - arm_pose[index] for index in range(3)]
    where = "圓心" if on_target else f"孔 {hole_number} "
    text = f"到第 {shot.number} 張{where}要鎖的位置還差   {xyz_text(left, signed=True)}"
    if max(abs(value) for value in left) < ARRIVED_MM:
        text += "（已到位）"
    return text


def summary_line(touches: Sequence[Touch]) -> str:
    """Mean difference, and how far apart the records are (same offset or not)."""
    differences = np.array([t.difference_mm for t in touches if t.difference_mm is not None])
    if not len(differences):
        return ""
    first, second = touches[-1].names
    mean = differences.mean(axis=0)
    text = (f"差的平均（{len(differences)} 筆）  "
            f"Δ{first} = {mean[0]:+.3f}   Δ{second} = {mean[1]:+.3f} mm")
    if len(differences) >= 2:
        spread = (differences.max(axis=0) - differences.min(axis=0)) * 1000.0
        text += (f"     各筆最大 − 最小  Δ{first} {spread[0]:.0f} µm"
                 f"   Δ{second} {spread[1]:.0f} µm")
    return text


def pose_lines(pose: Sequence[float | None]) -> list[str]:
    def text(name: str, value: float | None, unit: str) -> str:
        return f"{name} = " + ("—" if value is None else f"{value:.3f} {unit}")

    x, y, z, ez, ey, ex = pose
    return [
        "   ".join(text(*item) for item in (("X", x, "mm"), ("Y", y, "mm"), ("Z", z, "mm"))),
        "   ".join(text(*item) for item in (("EZ", ez, "°"), ("EY", ey, "°"), ("EX", ex, "°"))),
    ]


def settings_line(settings: dict[str, float]) -> str:
    parts = []
    if "exposure_us" in settings:
        parts.append(f"曝光 {settings['exposure_us']:.0f} µs")
    if "gain" in settings:
        parts.append(f"增益 {settings['gain']:g}")
    balance = [settings.get(f"balance_{color}") for color in ("red", "green", "blue")]
    if None not in balance:
        parts.append("白平衡 R {:.3f}  G {:.3f}  B {:.3f}".format(*balance))
    return "   ".join(parts)


def scaled(image: np.ndarray, box: tuple[int, int]) -> np.ndarray:
    """The whole picture, as large as fits in box (width, height)."""
    height, width = image.shape[:2]
    scale = min(max(box[0], 1) / width, max(box[1], 1) / height)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def with_cross(image: np.ndarray) -> np.ndarray:
    out = image.copy()
    height, width = out.shape[:2]
    cv2.line(out, (width // 2, 0), (width // 2, height - 1), _CROSS, 1)
    cv2.line(out, (0, height // 2), (width - 1, height // 2), _CROSS, 1)
    return out


def to_ppm(image: np.ndarray) -> bytes:
    """BGR picture -> PPM, which tkinter shows without Pillow."""
    height, width = image.shape[:2]
    return b"P6 %d %d 255\n" % (width, height) + cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes()


# ---- threads --------------------------------------------------------------------
class RobotMonitor(threading.Thread):
    """Keeps the latest robot position; the camera thread also reads through it."""

    def __init__(self, config: VisionConfig) -> None:
        super().__init__(name="robot", daemon=True)
        self._reader = AbbRwsReader(config.robot) if config.robot.rws_url else None
        self._lock = threading.Lock()  # one request at a time
        self._stop_event = threading.Event()
        self.pose: RobotPose | None = None
        self.error = ""

    @property
    def configured(self) -> bool:
        return self._reader is not None

    def read(self) -> RobotPose | None:
        if self._reader is None:
            return None
        with self._lock:
            try:
                self.pose, self.error = self._reader.read(), ""
            except RobotPoseError as exc:
                self.pose, self.error = None, str(exc)
            return self.pose

    def read_if_connected(self) -> RobotPose | None:
        """For a shot: no waiting for the time-out of a robot known to be away."""
        return self.read() if self.pose is not None else None

    def run(self) -> None:
        while self._reader is not None and not self._stop_event.is_set():
            found = self.read() is not None
            self._stop_event.wait(ROBOT_POLL_S if found else ROBOT_RETRY_S)
        if self._reader is not None:
            with self._lock:
                self._reader.close()

    def stop(self) -> None:
        self._stop_event.set()


class CameraWorker(threading.Thread):
    """Owns the camera: live pictures, and shots when asked. Results go to
    events as (kind, value): live, status, settings, shot, touch, message."""

    def __init__(self, config: VisionConfig, robot: RobotMonitor, folder_root: str | Path,
                 camera: Any = None, target: bool = False) -> None:
        super().__init__(name="camera", daemon=True)
        self.config = config
        self.robot = robot
        self.target = target
        self.camera = camera if camera is not None else BaslerCamera(config.camera)
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.live_box = (640, 480)  # set by the window
        self._folder_root = folder_root
        self._folder: SampleFolder | None = None  # created with the first shot
        self._requests: queue.Queue[list[float | None] | None] = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._live_shown = threading.Event()
        self._live_shown.set()

    def request_shot(self, typed: list[float | None] | None) -> bool:
        """False when a shot is already waiting."""
        try:
            self._requests.put_nowait(typed)
        except queue.Full:
            return False
        return True

    def live_done(self) -> None:
        """The window has drawn the live picture and can take the next one."""
        self._live_shown.set()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        settings_at = 0.0
        while not self._stop_event.is_set():
            try:
                if not self.camera.is_open:
                    self.camera.open()
                    info = self.camera.info
                    self.events.put(("status", f"相機 {info.model}  {info.ip_address}"))
                try:
                    typed = self._requests.get_nowait()
                except queue.Empty:
                    self._live()
                else:
                    self._shoot(typed)
                if time.monotonic() >= settings_at:
                    self.events.put(("settings", self.camera.settings()))
                    settings_at = time.monotonic() + SETTINGS_POLL_S
            except CameraError as exc:
                self.camera.close()
                self.events.put(("status", f"相機未連線：{exc}"))
                self._stop_event.wait(CAMERA_RETRY_S)
            except Exception as exc:  # noqa: BLE001 - keep the window alive, show why
                LOGGER.exception("camera thread")
                self.events.put(("message", f"錯誤：{exc}"))
                self._stop_event.wait(CAMERA_RETRY_S)
        self.camera.close()

    def _live(self) -> None:
        image = self.camera.grab()
        if self._live_shown.is_set():  # otherwise the window is behind: skip this one
            self._live_shown.clear()
            self.events.put(("live", to_ppm(with_cross(scaled(image, self.live_box)))))

    def _shoot(self, typed: list[float | None] | None) -> None:
        if self._folder is None:
            self._folder = SampleFolder(self._folder_root)
        try:
            shot = take_shot(self.camera, self.robot.read_if_connected, typed, self._folder,
                             self.config, self.target)
        except RobotMoved:
            self.events.put(("message", "拍照時手臂還在動，這張沒有存，停穩後再拍一次。"))
            return
        self.events.put(("shot", (shot, self._folder.path)))


# ---- window ---------------------------------------------------------------------
class CalibrationWindow:
    def __init__(self, root: Any, worker: CameraWorker, robot: RobotMonitor,
                 config: VisionConfig) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk, self.root = tk, root
        self.worker, self.robot, self.config = worker, robot, config
        self.target = worker.target
        self._shot_image: np.ndarray | None = None
        self._photos: dict[str, Any] = {}  # tkinter drops pictures nobody references
        self._waiting = False
        self._last_shot: Shot | None = None  # the one a touch is compared with
        self._folder: Path | None = None
        self._shot_text: list[str] = []
        self._touches: list[Touch] = []
        what = "圓心" if self.target else "孔"

        root.title(f"校正：{'圓心' if self.target else '螺絲孔'}與手臂座標")
        font, big = ("Microsoft JhengHei UI", 11), ("Microsoft JhengHei UI", 12, "bold")
        root.option_add("*Font", font)
        ttk.Style(root).configure(".", font=font)
        ttk.Style(root).configure("Treeview", rowheight=26)
        for column in (0, 1):
            root.columnconfigure(column, weight=1, uniform="pictures")
        root.rowconfigure(1, weight=1)

        self.status = tk.StringVar(value="相機連線中…")
        self.settings = tk.StringVar()
        ttk.Label(root, textvariable=self.status, font=big).grid(
            row=0, column=0, sticky="w", padx=10, pady=(8, 4))
        ttk.Label(root, textvariable=self.settings).grid(
            row=0, column=1, sticky="e", padx=10, pady=(8, 4))

        self.live = tk.Canvas(root, background="#202020", highlightthickness=0)
        self.shot = tk.Canvas(root, background="#202020", highlightthickness=0)
        self.live.grid(row=1, column=0, sticky="nsew", padx=(10, 5))
        self.shot.grid(row=1, column=1, sticky="nsew", padx=(5, 10))
        self.live.bind("<Configure>", self._live_resized)
        self.shot.bind("<Configure>", lambda _event: self._draw_shot())

        left = ttk.Frame(root)
        left.grid(row=2, column=0, sticky="nsew", padx=(10, 5), pady=8)
        left.columnconfigure(0, weight=1)
        buttons = ttk.Frame(left)
        buttons.grid(row=0, column=0, sticky="ew")
        buttons.columnconfigure((0, 1), weight=1, uniform="buttons")
        self.button = ttk.Button(buttons, text="拍照（Enter）", command=self.take, takefocus=False)
        self.button.grid(row=0, column=0, sticky="ew", ipady=8, padx=(0, 4))
        self.touch_button = ttk.Button(buttons, text=f"手臂已移到{what}上，記錄（空白鍵）",
                                       command=self.touch, takefocus=False)
        self.touch_button.grid(row=0, column=1, sticky="ew", ipady=8, padx=(4, 0))
        self.hole = tk.IntVar(value=1)
        if not self.target:
            choice = ttk.Frame(buttons)
            choice.grid(row=1, column=1, sticky="w", padx=(4, 0), pady=(4, 0))
            ttk.Label(choice, text="起子移到：").pack(side="left")
            for number in (1, 2):
                ttk.Radiobutton(choice, text=f"孔 {number}", variable=self.hole, value=number,
                                takefocus=False).pack(side="left", padx=4)
        arm = ttk.LabelFrame(left, text="手臂座標（目前）")
        arm.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.arm = tk.StringVar()
        ttk.Label(arm, textvariable=self.arm, justify="left", wraplength=680).pack(
            anchor="w", padx=8, pady=6)
        self.remaining = tk.StringVar()  # to the screw position, while jogging there
        ttk.Label(arm, textvariable=self.remaining, font=big, foreground="#0050a0",
                  justify="left", wraplength=680).pack(anchor="w", padx=8, pady=(0, 6))
        self.typed = tk.StringVar()
        if not robot.configured:
            row = ttk.Frame(arm)
            row.pack(fill="x", padx=8, pady=(0, 8))
            ttk.Label(row, text="手動輸入 X Y [Z EZ EY EX]：").pack(side="left")
            ttk.Entry(row, textvariable=self.typed).pack(side="left", fill="x", expand=True)
        self.axes = config.robot.image_axes
        pair = "Δ{}, Δ{} (mm)".format(*axis_names(self.axes))
        columns = [("number", "#", 45), ("pixel", f"{what} (px)", 140),
                   ("camera", f"相機換算 {pair}", 175), ("move", f"手臂移動 {pair}", 175),
                   ("diff", f"差 {pair}", 160)]
        if self.target:
            columns.append(("offset", "B − A (µm)", 130))
        self._columns = [name for name, _, _ in columns]
        self.table = ttk.Treeview(left, columns=self._columns, show="headings",
                                  height=5, takefocus=False)
        for name, title, width in columns:
            self.table.heading(name, text=title)
            self.table.column(name, width=width, anchor="e")
        self.table.grid(row=2, column=0, sticky="ew", pady=(8, 0))
        self.summary = tk.StringVar()
        ttk.Label(left, textvariable=self.summary).grid(row=3, column=0, sticky="w", pady=(6, 0))

        right = ttk.LabelFrame(root, text="這次拍照的結果")
        right.grid(row=2, column=1, sticky="nsew", padx=(5, 10), pady=8)
        self.result = tk.StringVar(value="還沒拍照")
        ttk.Label(right, textvariable=self.result, justify="left", wraplength=720).pack(
            anchor="nw", padx=8, pady=6)

        root.bind("<Return>", lambda _event: self.take())
        root.bind("<space>", self._space)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll()

    def _typed_pose(self) -> tuple[bool, list[float | None] | None]:
        """(False, None) after showing why the typed position is not valid."""
        text = self.typed.get().strip()
        if not text:
            return True, None
        try:
            return True, parse_typed_pose(text)
        except ValueError:
            self.result.set("手動輸入的手臂座標格式不對：要 2 到 6 個數字，例如 512.300 -140.250")
            return False, None

    def _busy(self, text: str) -> None:
        self._waiting = True
        self.button.state(["disabled"])
        self.touch_button.state(["disabled"])
        self.result.set(text)

    def _done(self) -> None:
        self._waiting = False
        self.button.state(["!disabled"])
        self.touch_button.state(["!disabled"])

    def take(self) -> None:
        if self._waiting:
            return
        ok, typed = self._typed_pose()
        if ok and self.worker.request_shot(typed):
            self._busy("拍照中…")

    def _space(self, event: Any) -> None:
        if event.widget.winfo_class() not in ("Entry", "TEntry"):  # a space typed in X Y
            self.touch()

    def touch(self) -> None:
        if self._waiting:
            return
        shot, folder = self._last_shot, self._folder
        if shot is None or folder is None:
            self.result.set(f"先拍一張找到{'圓' if self.target else '孔'}的照片，"
                            "再把手臂移過去按記錄。")
            return
        ok, typed = self._typed_pose()
        if not ok:
            return
        hole = 1 if self.target else self.hole.get()
        self._busy("讀手臂座標中…")
        threading.Thread(target=self._touch_thread, args=(shot, hole, typed, folder),
                         name="touch", daemon=True).start()

    def _touch_thread(self, shot: Shot, hole: int, typed: list[float | None] | None,
                      folder: Path) -> None:
        try:
            event = touch_job(self.robot.read, shot, hole, typed, folder, self.config)
        except Exception as exc:  # noqa: BLE001 - the window must not stay disabled
            LOGGER.exception("touch")
            event = ("message", f"錯誤：{exc}")
        self.worker.events.put(event)

    def _live_resized(self, event: Any) -> None:
        self.worker.live_box = (event.width, event.height)

    def _show(self, canvas: Any, name: str, data: bytes) -> None:
        photo = self.tk.PhotoImage(data=data, format="PPM")
        self._photos[name] = photo
        canvas.delete("all")
        canvas.create_image(canvas.winfo_width() // 2, canvas.winfo_height() // 2, image=photo)

    def _draw_shot(self) -> None:
        if self._shot_image is None:
            return
        box = self.shot.winfo_width(), self.shot.winfo_height()
        self._show(self.shot, "shot", to_ppm(scaled(self._shot_image, box)))

    def _poll(self) -> None:
        while True:
            try:
                kind, value = self.worker.events.get_nowait()
            except queue.Empty:
                break
            if kind == "live":
                self._show(self.live, "live", value)
                self.worker.live_done()
            elif kind == "status":
                self.status.set(value)
                if value.startswith("相機未連線"):
                    self.settings.set("")
            elif kind == "settings":
                self.settings.set(settings_line(value))
            elif kind == "message":
                self._done()
                self.result.set(value)
            elif kind == "shot":
                self._done()
                self._add_shot(*value)
            elif kind == "touch":
                self._done()
                self._add_touch(value)
        if not self.robot.configured:
            self.arm.set("沒有設定手臂（configs/config.json 的 robot.rws_url）")
        elif self.robot.pose is not None:
            self.arm.set("\n".join(pose_lines(pose_values(self.robot.pose))))
        else:
            self.arm.set(f"手臂未連線  {self.robot.error}")
        self.remaining.set(self._remaining_text())
        self._after = self.root.after(UI_POLL_MS, self._poll)

    def _remaining_text(self) -> str:
        shot, pose = self._last_shot, self.robot.pose
        if shot is None or not shot.holes or pose is None:
            return ""
        number = 1 if self.target else min(self.hole.get(), len(shot.holes))
        return remaining_text(shot, number, pose_values(pose), self.config, self.target)

    def _pixel_text(self, number: int, hole: Hole) -> str:
        text = f"{hole.x:.1f}, {hole.y:.1f}"
        return text if self.target else f"{number}: {text}"

    def _add_shot(self, shot: Shot, folder: Path) -> None:
        self._shot_image = shot.image
        self._draw_shot()
        height, width = shot.image.shape[:2]
        lines = shot_lines(shot, (width, height), self.config)
        if any(value is not None for value in shot.pose):
            lines.append("拍照時手臂   " + pose_lines(shot.pose)[0])
        else:
            lines.append("拍照時手臂   沒有座標")
        self._last_shot = shot if shot.number is not None else None
        if shot.number is not None:
            self._folder = folder
            lines.append(f"已存第 {shot.number} 筆：{folder}")
            if screw_target(shot.pose, shot.holes[0], self.config) is not None:
                lines.append("照「要鎖的座標」手動移過去，看起子有沒有對準；"
                             "對準後按空白鍵或「記錄」，會算出實際 − 預測。")
            elif shot.pose[0] is not None and shot.pose[1] is not None:
                lines.append(f"把起子移到{'圓心' if self.target else '孔'}上，"
                             "按空白鍵或「記錄」比對手臂和相機。")
            hole = shot.holes[0]
            values = {
                "number": shot.number,
                "pixel": self._pixel_text(1, hole),
                "camera": xy_text(to_robot(camera_mm(hole, self.config.calibration), self.axes),
                                  signed=True),
                "move": "—",
                "diff": "—",
            }
            if self.target:
                um = offset_um(shot.target, self.config.calibration)
                values["offset"] = "—" if um is None else f"{um[0]:+.1f}, {um[1]:+.1f}"
            self.table.insert("", 0, iid=str(shot.number),
                              values=[values[name] for name in self._columns])
            self.typed.set("")  # so the next shot cannot keep an old position
        self._shot_text = lines
        self.result.set("\n".join(lines))

    def _add_touch(self, touch: Touch) -> None:
        self._touches.append(touch)
        iid = str(touch.sample)
        if self.table.exists(iid):
            self.table.set(iid, "pixel", self._pixel_text(touch.hole_number, touch.hole))
            self.table.set(iid, "camera", xy_text(touch.expected_mm, signed=True))
            self.table.set(iid, "move", xy_text(touch.move_mm, signed=True))
            self.table.set(iid, "diff", xy_text(touch.difference_mm, signed=True))
        lines = [*self._shot_text, "", *touch_lines(touch, self.target),
                 f"已記錄：{self._folder / TOUCH_TXT}（記事本看）、{TOUCH_CSV}"]
        self.result.set("\n".join(lines))
        self.summary.set(summary_line(self._touches))
        self.typed.set("")

    def close(self) -> None:
        self.root.after_cancel(self._after)
        self.worker.stop()
        self.robot.stop()
        self.worker.join(self.config.camera.grab_timeout_ms / 1000 + 2)
        self.robot.join(4)
        self.root.destroy()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )
    parser.add_argument("--config", default=str(CONFIG_PATH), help="configs/config.json")
    parser.add_argument("--output", default="results_calibration", help="capture output folder")
    parser.add_argument("--target", action="store_true",
                        help="find the printed ring/dot centre instead of the screw holes")
    parser.add_argument("--report", metavar="FOLDER",
                        help=f"only write FOLDER/{TOUCH_TXT} from its {TOUCH_CSV}, no window")
    args = parser.parse_args(argv)
    if args.report:
        try:
            print(write_touch_report(args.report))
        except (OSError, ValueError) as exc:
            print(f"cannot write {TOUCH_TXT}: {exc}")
            return 1
        return 0
    setup_logging()
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"invalid {args.config}: {exc}")
        return 2
    try:  # sharp text on scaled Windows displays
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (AttributeError, OSError):
        pass
    import tkinter

    root = tkinter.Tk()
    root.geometry("1560x940+40+20")
    robot = RobotMonitor(config)
    worker = CameraWorker(config, robot, args.output, target=args.target)
    CalibrationWindow(root, worker, robot, config)
    robot.start()
    worker.start()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
