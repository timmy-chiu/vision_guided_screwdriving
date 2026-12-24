"""Calibration pictures with the robot position read at the same moment, and
the pixel -> robot relation fitted from them (camera mounted on the arm).

Each Enter: robot position -> picture -> robot position again (a sample taken
while the arm was still moving is dropped) -> screw-hole detection. The
picture and one row of samples.csv (robot X Y Z EZ EY EX, hole pixels) are
saved under results_calibration/<date_time>/. Without robot.rws_url in
configs/config.json, or when the controller does not answer, the position is
typed in instead.

With --target the printed ring/dot centre is hole 1 instead, and a blue ink
mark (tool pressed at 0 and 90 degrees) is saved as mark_x/y_px with B - A.

  python calibration_capture.py                      take samples (Enter = one, q = quit)
  python calibration_capture.py --target             same, on the printed target sheet
  python calibration_gui.py                          same as --target, in a window with live view
  python calibration_capture.py --fit <samples.csv>  camera axes, um/px, residuals, repeats
  python robot_pose.py                               only print the robot position

Keep Z and the tool angles of the production picture pose. Move the robot in
both X and Y (a 3x3 grid, or a line along X plus a line along Y) so the hole
crosses most of the image; repeat a position to see the repeatability.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from basler_camera import BaslerCamera, CameraError
from robot_pose import AbbRwsReader, RobotPose, RobotPoseError
from screw_hole_detector import DetectionError, Hole, detect_holes, order_holes, write_image
from target_detector import InkMark, analyse_target, annotate_target, describe
from vision_config import CONFIG_PATH, load_config
from vision_cycle import setup_logging

CSV_FIELDS = (
    "sample", "time", "image",
    "robot_x", "robot_y", "robot_z", "robot_ez", "robot_ey", "robot_ex",
    "holes", "hole1_x_px", "hole1_y_px", "hole2_x_px", "hole2_y_px",
    "mark_x_px", "mark_y_px", "turn_match",
)
# Readings before and after the picture further apart than this: the arm was moving.
MOVING_MM = 0.002
MOVING_DEG = 0.002
# Robot readings this close are the same position (repeatability groups).
SAME_POSITION_MM = 0.005
# Larger spreads mean Z or the tool angle changed between samples.
MAX_Z_SPREAD_MM = 0.05
MAX_ANGLE_SPREAD_DEG = 0.05


# ---- capture ------------------------------------------------------------------
def _rotation(ez: float, ey: float, ex: float) -> np.ndarray:
    """ABB Euler ZYX in degrees -> R = Rz(EZ) Ry(EY) Rx(EX)."""
    z, y, x = np.radians([ez, ey, ex])
    cz, sz, cy, sy, cx, sx = np.cos(z), np.sin(z), np.cos(y), np.sin(y), np.cos(x), np.sin(x)
    return (
        np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
        @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        @ np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    )


def turn_deg(before: Sequence[float], after: Sequence[float]) -> float:
    """How far the tool turned between two orientations (EZ, EY, EX in degrees).

    Not the Euler differences: near EY = +-90 degrees EZ and EX swing against
    each other by many times the real turn (with EY = -86 a still arm reads
    0.003 degree changes in EZ and EX, a real turn of 0.0005 degree)."""
    relative = _rotation(*before).T @ _rotation(*after)
    sine = np.linalg.norm([relative[2, 1] - relative[1, 2], relative[0, 2] - relative[2, 0],
                           relative[1, 0] - relative[0, 1]]) / 2.0
    cosine = (np.trace(relative) - 1.0) / 2.0
    return math.degrees(math.atan2(sine, cosine))


def _angles(pose: RobotPose) -> tuple[float, float, float]:
    return pose.ez_deg, pose.ey_deg, pose.ex_deg


def _moved(before: RobotPose, after: RobotPose) -> bool:
    return (
        math.dist((before.x_mm, before.y_mm, before.z_mm), (after.x_mm, after.y_mm, after.z_mm))
        > MOVING_MM
        or turn_deg(_angles(before), _angles(after)) > MOVING_DEG
    )


def parse_typed_pose(text: str) -> list[float | None]:
    """'X Y' or 'X Y Z EZ EY EX' (mm, deg), space or comma separated -> 6 values,
    None for the ones not typed."""
    values = [float(part) for part in text.replace(",", " ").split()]
    if not 2 <= len(values) <= 6 or not all(math.isfinite(value) for value in values):
        raise ValueError("type 2 to 6 numbers: X Y [Z EZ EY EX]")
    return values + [None] * (6 - len(values))


def _ask_pose() -> list[float | None] | None:
    while True:
        text = input("  robot X Y [Z EZ EY EX] (mm, deg; empty = drop this sample): ").strip()
        if not text:
            return None
        try:
            return parse_typed_pose(text)
        except ValueError as exc:
            print(f"  {exc}")


def _read(reader: AbbRwsReader | None) -> RobotPose | None:
    if reader is None:
        return None
    try:
        return reader.read()
    except RobotPoseError as exc:
        print(f"  robot position not read: {exc}")
        return None


def sample_row(
    number: int,
    image_name: str,
    pose: Sequence[float | None],
    holes: Sequence[Hole],
    mark: InkMark | None = None,
) -> dict[str, str]:
    def text(value: float | None, digits: int) -> str:
        return "" if value is None else f"{value:.{digits}f}"

    row = {
        "sample": str(number),
        "time": datetime.now().isoformat(timespec="milliseconds"),
        "image": image_name,
        "holes": str(len(holes)),
    }
    for key, value in zip(CSV_FIELDS[3:9], pose):
        row[key] = text(value, 4)
    for i in (1, 2):
        hole = holes[i - 1] if len(holes) >= i else None
        row[f"hole{i}_x_px"] = text(None if hole is None else hole.x, 3)
        row[f"hole{i}_y_px"] = text(None if hole is None else hole.y, 3)
    row["mark_x_px"] = text(None if mark is None else mark.x, 3)
    row["mark_y_px"] = text(None if mark is None else mark.y, 3)
    row["turn_match"] = text(None if mark is None else mark.turn_match, 3)
    return row


class RobotMoved(RuntimeError):
    """The arm was still moving while the picture was taken."""


def picture_with_pose(
    camera: BaslerCamera, read: Callable[[], RobotPose | None]
) -> tuple[np.ndarray, RobotPose | None]:
    """One picture and the robot position at that moment (None when read gives
    none). Raises CameraError, or RobotMoved when the arm did not stand still."""
    before = read()
    image = camera.grab()
    after = read() if before is not None else None
    if before is not None and after is not None and _moved(before, after):
        raise RobotMoved("the robot moved during the picture")
    return image, after if after is not None else before


def still_pose(
    read: Callable[[], RobotPose | None], pause: Callable[[], None]
) -> RobotPose | None:
    """The robot position read twice with a pause between (None when read gives
    none). Raises RobotMoved when the two readings differ."""
    before = read()
    if before is None:
        return None
    pause()
    after = read()
    if after is None:
        return None
    if _moved(before, after):
        raise RobotMoved("the robot is still moving")
    return after


class SampleFolder:
    """<root>/<date_time>/ with the pictures and samples.csv."""

    def __init__(self, root: str | Path) -> None:
        self.path = Path(root) / f"{datetime.now():%Y%m%d_%H%M%S}"
        self.path.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.path / "samples.csv"
        self.count = 0
        with self.csv_path.open("w", newline="", encoding="utf-8-sig") as file:
            csv.DictWriter(file, fieldnames=CSV_FIELDS).writeheader()

    def add(
        self,
        image: np.ndarray,
        pose: Sequence[float | None],
        holes: Sequence[Hole],
        mark: InkMark | None = None,
        annotated: np.ndarray | None = None,
        annotated_suffix: str = "target",
    ) -> int:
        """Saves the picture and its row; returns the sample number. The
        annotated picture goes to <number>_<annotated_suffix>.png."""
        number = self.count + 1
        name = f"{number:03d}.png"
        write_image(self.path / name, image)
        if annotated is not None:
            write_image(self.path / f"{number:03d}_{annotated_suffix}.png", annotated)
        with self.csv_path.open("a", newline="", encoding="utf-8-sig") as file:
            csv.DictWriter(file, fieldnames=CSV_FIELDS).writerow(
                sample_row(number, name, pose, holes, mark)
            )
        self.count = number
        return number


def pose_values(pose: RobotPose) -> list[float | None]:
    return [pose.x_mm, pose.y_mm, pose.z_mm, pose.ez_deg, pose.ey_deg, pose.ex_deg]


def capture(args: argparse.Namespace) -> int:
    setup_logging()
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"invalid {args.config}: {exc}")
        return 2
    folder = SampleFolder(args.output)
    reader = AbbRwsReader(config.robot) if config.robot.rws_url else None
    print(f"samples -> {folder.csv_path}")
    print(f"robot position: {config.robot.rws_url or 'typed in (robot.rws_url is null)'}")
    camera = BaslerCamera(config.camera)
    first_hole_count = None
    try:
        while True:
            try:
                if input(f"[{folder.count + 1}] Enter = take sample, q = quit: ").strip().lower() == "q":
                    break
            except EOFError:
                break
            try:
                if not camera.is_open:
                    camera.open()
                image, read = picture_with_pose(camera, lambda: _read(reader))
            except CameraError as exc:
                print(f"  camera: {exc}")
                camera.close()
                continue
            except RobotMoved as exc:
                print(f"  {exc}: sample dropped, take it again")
                continue
            if read is not None:
                pose = pose_values(read)
            else:
                typed = _ask_pose()
                if typed is None:
                    print("  sample dropped")
                    continue
                pose = typed
            mark, report, annotated = None, [], None
            try:
                if args.target:
                    result = analyse_target(image, config.target)
                    holes, mark = [result.ring.as_hole()], result.mark
                    report = describe(result, config.calibration)[1:]
                    annotated = annotate_target(image, result, config.calibration)
                else:
                    holes = order_holes(detect_holes(image, config.detector), config.plc.pose1_side)
            except DetectionError as exc:
                holes = []
                print(f"  no {'target' if args.target else 'hole'} found: {exc}")
            number = folder.add(image, pose, holes, mark, annotated)
            found = "  ".join(
                f"{'target' if args.target else f'hole{i}'} px=({hole.x:.2f}, {hole.y:.2f})"
                for i, hole in enumerate(holes, 1)
            )
            print(f"  #{number} robot X={pose[0]:.3f} Y={pose[1]:.3f}  {found}")
            for line in report:
                print(f"  {line}")
            if holes and first_hole_count is None:
                first_hole_count = len(holes)
            elif holes and len(holes) != first_hole_count:
                print(
                    f"  WARNING: {len(holes)} hole(s) now, {first_hole_count} before: "
                    "hole1/hole2 may now be a different hole (one left the picture)"
                )
    except KeyboardInterrupt:
        print()
    finally:
        camera.close()
        if reader is not None:
            reader.close()
    print(f"{folder.count} sample(s) in {folder.csv_path}")
    if folder.count:
        print(f"next: python calibration_capture.py --fit {folder.csv_path}")
    return 0


# ---- fit ----------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    number: str
    robot_xy: tuple[float, float]
    robot_z: float | None
    robot_angles: tuple[float, float, float] | None  # EZ, EY, EX
    pixel: tuple[float, float]


def load_samples(path: str | Path, hole: int = 1) -> tuple[list[Sample], list[str]]:
    """Rows that have the robot X/Y and the chosen hole; notes on rows left out."""
    samples, notes, hole_counts = [], [], set()
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            number = row.get("sample") or "?"

            def number_or_none(key: str) -> float | None:
                text = (row.get(key) or "").strip()
                return float(text) if text else None

            try:
                x, y = number_or_none("robot_x"), number_or_none("robot_y")
                u, v = number_or_none(f"hole{hole}_x_px"), number_or_none(f"hole{hole}_y_px")
                z = number_or_none("robot_z")
                angles = [number_or_none(key) for key in ("robot_ez", "robot_ey", "robot_ex")]
            except ValueError as exc:
                notes.append(f"sample {number} left out: {exc}")
                continue
            if None in (x, y):
                notes.append(f"sample {number} left out: no robot X/Y")
                continue
            if None in (u, v):
                notes.append(f"sample {number} left out: no hole {hole}")
                continue
            if (row.get("holes") or "").strip():
                hole_counts.add(row["holes"].strip())
            samples.append(Sample(
                number, (x, y), z,
                None if None in angles else (angles[0], angles[1], angles[2]),
                (u, v),
            ))
    if len(hole_counts) > 1:
        notes.append(
            f"the number of holes found changed between samples ({sorted(hole_counts)}): "
            f"check that hole {hole} is the same hole in every picture"
        )
    return samples, notes


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _spread(values: Sequence[float]) -> float:
    return max(values) - min(values) if len(values) else 0.0


def fit_pixel_to_robot(pixels: np.ndarray, robot: np.ndarray) -> np.ndarray:
    """Least squares 2x3 M with robot_xy = M @ (u, v, 1).

    The camera rides on the arm, so the hole moves the opposite way in the
    picture: moving the arm along a direction d shifts the hole by -d.
    """
    pixels = np.asarray(pixels, dtype=np.float64)
    robot = np.asarray(robot, dtype=np.float64)
    if len(pixels) < 3:
        raise ValueError(f"need at least 3 samples, got {len(pixels)}")
    spread = np.linalg.svd(robot - robot.mean(axis=0), compute_uv=False)
    if spread[0] <= 0 or spread[1] < 0.1 * spread[0]:
        raise ValueError(
            "the robot positions lie (almost) on one line: move the robot in both X and Y"
        )
    design = np.column_stack([pixels, np.ones(len(pixels))])
    solution, *_ = np.linalg.lstsq(design, robot, rcond=None)
    return solution.T


def _axis_text(direction: np.ndarray) -> str:
    """Direction in the robot X/Y plane -> 'robot -X (180.21 deg from +X, 0.21 off)'."""
    angle = math.degrees(math.atan2(direction[1], direction[0]))
    nearest = round(angle / 90.0) * 90
    name = {0: "+X", 90: "+Y", 180: "-X", -180: "-X", -90: "-Y"}[nearest]
    return f"robot {name}  ({angle:.2f} deg from robot +X, {_wrap_deg(angle - nearest):+.2f} deg off)"


@dataclass(frozen=True)
class FitReport:
    matrix: np.ndarray            # 2x3, robot_xy = matrix @ (u, v, 1)
    um_per_px: tuple[float, float]  # along image x, image y
    image_x_in_robot: np.ndarray  # unit vector: moving right in the picture
    image_y_in_robot: np.ndarray  # unit vector: moving down in the picture
    mirrored: bool
    axes_angle_deg: float          # between image x and image y, in the robot plane
    residual_um: np.ndarray       # n x 2, robot reading - position from the picture
    repeats: list[tuple[tuple[float, float], list[str], float]]  # position, samples, spread um


def analyse(samples: Sequence[Sample]) -> FitReport:
    pixels = np.array([s.pixel for s in samples])
    robot = np.array([s.robot_xy for s in samples])
    matrix = fit_pixel_to_robot(pixels, robot)
    linear = matrix[:, :2]
    scale = np.linalg.norm(linear, axis=0)
    # Camera on the arm: the picture axes point opposite to the fitted columns.
    image_x, image_y = -linear[:, 0] / scale[0], -linear[:, 1] / scale[1]
    cosine = float(np.clip(image_x @ image_y, -1.0, 1.0))
    residual = (robot - (np.column_stack([pixels, np.ones(len(pixels))]) @ matrix.T)) * 1000.0

    repeats = []
    groups: list[list[int]] = []
    for i, xy in enumerate(robot):
        for group in groups:
            if np.linalg.norm(robot[group[0]] - xy) <= SAME_POSITION_MM:
                group.append(i)
                break
        else:
            groups.append([i])
    for group in groups:
        if len(group) < 2:
            continue
        # Hole positions converted to mm: how far the arm really landed from each other.
        offsets = (pixels[group] - pixels[group].mean(axis=0)) @ linear.T
        spread_um = float(np.max(np.linalg.norm(offsets, axis=1))) * 1000.0
        repeats.append((tuple(robot[group[0]]), [samples[i].number for i in group], spread_um))

    return FitReport(
        matrix=matrix,
        um_per_px=(float(scale[0]) * 1000.0, float(scale[1]) * 1000.0),
        image_x_in_robot=image_x,
        image_y_in_robot=image_y,
        mirrored=bool(np.linalg.det(linear) < 0),
        axes_angle_deg=math.degrees(math.acos(cosine)),
        residual_um=residual,
        repeats=repeats,
    )


def fit(args: argparse.Namespace) -> int:
    try:
        samples, notes = load_samples(args.fit, args.hole)
    except OSError as exc:
        print(f"cannot read {args.fit}: {exc}")
        return 2
    for note in notes:
        print(f"note: {note}")
    try:
        report = analyse(samples)
    except ValueError as exc:
        print(f"cannot fit: {exc}")
        return 1

    robot = np.array([s.robot_xy for s in samples])
    print(f"{len(samples)} samples, hole {args.hole}; robot moved "
          f"X {_spread(robot[:, 0]):.3f} mm, Y {_spread(robot[:, 1]):.3f} mm")
    heights = [s.robot_z for s in samples if s.robot_z is not None]
    if heights and _spread(heights) > MAX_Z_SPREAD_MM:
        print(f"WARNING: Z changed by {_spread(heights):.3f} mm between samples")
    angles = [s.robot_angles for s in samples if s.robot_angles is not None]
    if angles:
        angle_spread = max(
            _spread([_wrap_deg(a[k] - angles[0][k]) for a in angles]) for k in range(3)
        )
        if angle_spread > MAX_ANGLE_SPREAD_DEG:
            print(f"WARNING: the tool angle (EZ/EY/EX) changed by {angle_spread:.3f} deg "
                  "between samples: keep it fixed, the fit assumes pure X/Y moves")

    m = report.matrix
    print("\npixel -> robot (mm), u = image x px, v = image y px:")
    print(f"  X = {m[0, 0]:+.7f}*u {m[0, 1]:+.7f}*v {m[0, 2]:+.4f}")
    print(f"  Y = {m[1, 0]:+.7f}*u {m[1, 1]:+.7f}*v {m[1, 2]:+.4f}")
    print(f"image x (right): {report.um_per_px[0]:.4f} um/px, points to "
          f"{_axis_text(report.image_x_in_robot)}")
    print(f"image y (down) : {report.um_per_px[1]:.4f} um/px, points to "
          f"{_axis_text(report.image_y_in_robot)}")
    print("image x->y turns " + (
        "the opposite way to robot X->Y: one axis is mirrored"
        if report.mirrored else "the same way as robot X->Y: not mirrored"
    ))
    print(f"angle between image x and y in the robot plane: {report.axes_angle_deg:.3f} deg")
    print(f"for calibration in configs/config.json: mm_per_pixel_x={report.um_per_px[0] / 1000:.7f}"
          f", mm_per_pixel_y={report.um_per_px[1] / 1000:.7f} (scale only; the program does "
          "not turn or mirror the axes)")

    norms = np.linalg.norm(report.residual_um, axis=1)
    worst = int(np.argmax(norms))
    print(f"\nrobot reading - position from the picture: RMS {math.sqrt(np.mean(norms ** 2)):.1f} um, "
          f"max {norms[worst]:.1f} um (sample {samples[worst].number})")
    print("  sample    robot_x    robot_y   dx_um   dy_um")
    for sample, (dx, dy) in zip(samples, report.residual_um):
        print(f"  {sample.number:>6} {sample.robot_xy[0]:10.3f} {sample.robot_xy[1]:10.3f} "
              f"{dx:7.1f} {dy:7.1f}")
    if report.repeats:
        print("\nsame robot reading, taken again (repeatability seen by the camera):")
        for (x, y), numbers, spread_um in report.repeats:
            print(f"  X={x:.3f} Y={y:.3f}  samples {', '.join(numbers)}: "
                  f"max {spread_um:.1f} um from their mean")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )
    parser.add_argument("--config", default=str(CONFIG_PATH), help="configs/config.json")
    parser.add_argument("--output", default="results_calibration", help="capture output folder")
    parser.add_argument("--target", action="store_true",
                        help="capture: printed ring/dot centre as hole 1, and the ink mark")
    parser.add_argument("--fit", metavar="SAMPLES_CSV", help="analyse a samples.csv")
    parser.add_argument("--hole", type=int, choices=(1, 2), default=1,
                        help="--fit: which hole column (hole1 = Pose1 side)")
    args = parser.parse_args(argv)
    return fit(args) if args.fit else capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
