"""Production flow: PLC trigger -> Basler camera -> screw-hole detector -> VisionResult.

Pose X, Y is how far the arm has to move from the picture pose to screw the
hole, along the robot axes of image x and image y (VisionConfig.arm_move_mm).

Settings come from configs/config.json (read once at start; restart after editing):
  plc.pose1_side   which hole goes to Pose[0]: left | right | top | bottom of the image
  plc.wait_for_running  false: ignore the PLC Equipment_status (tests only)
  calibration      pixel -> mm, must be set
  detector         algorithm parameters
  camera           Basler camera selection, exposure, gain, grab timeout
  images           which raw pictures are kept (none | failed | all) and for how long
  robot            image_x/y_axis and tool_offset_mm: camera -> arm move, must be set;
                   --snap prints the arm position when rws_url is set
  target           printed calibration target and blue ink mark (--target)

  python vision_runner.py                 run the PLC loop (Ctrl+C to stop)
  python vision_runner.py --list-cameras  show the cameras pylon can see
  python vision_runner.py --snap          one picture + detection, no PLC
  python vision_runner.py --snap --target printed ring/dot centre instead of the
                                          holes, and the blue ink crossing
  python vision_runner.py --target        PLC loop sending the ring/dot centre as
                                          Pose1: calibration runs only
"""

from __future__ import annotations

import argparse
import logging
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from basler_camera import BaslerCamera, CameraError, list_cameras
from opcua_io import OPCUA_CONFIG_PATH, OpcUaClient, to_plc_int
from robot_pose import AbbRwsReader, RobotPoseError
from screw_hole_detector import (
    DetectionError,
    Hole,
    annotate,
    detect_holes,
    order_holes,
    robot_values,
    write_image,
)
from target_detector import analyse_target, annotate_target, describe, detect_ring
from vision_config import (
    CONFIG_PATH,
    DetectorConfig,
    ImageLogConfig,
    TargetConfig,
    VisionConfig,
    load_config,
)
from vision_cycle import (
    ErrorCode,
    HardwareFailure,
    VisionCycle,
    VisionFailure,
    disable_console_quick_edit,
    setup_logging,
)

PROJECT_DIR = Path(__file__).resolve().parent
LOG_DIR = PROJECT_DIR / "logs"
LOGGER = logging.getLogger("vision_runner")


class ImageSaver:
    """Writes raw pictures to <directory>/<YYYY-MM-DD>/ in a background thread,
    so saving never delays the PLC result. Day folders older than keep_days
    are deleted."""

    MAX_PENDING = 4  # more unsaved pictures than this: skip, do not pile up memory

    def __init__(
        self, config: ImageLogConfig, root: Path = PROJECT_DIR, *, background: bool = True
    ) -> None:
        self.mode = config.save
        directory = Path(config.directory)
        self.directory = directory if directory.is_absolute() else root / directory
        self.keep_days = config.keep_days
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="image-saver")
            if background and self.mode != "none" else None
        )
        self._lock = threading.Lock()
        self._pending = 0
        self._pruned_on: date | None = None

    def wants(self, ok: bool) -> bool:
        return self.mode == "all" or (self.mode == "failed" and not ok)

    def save(self, image: np.ndarray, ok: bool) -> None:
        if not self.wants(ok):
            return
        now = datetime.now()
        if self._executor is None:
            self._write(image, ok, now)
            return
        with self._lock:
            if self._pending >= self.MAX_PENDING:
                LOGGER.warning("image saving is behind, picture not saved")
                return
            self._pending += 1
        self._executor.submit(self._write, image, ok, now)

    def _write(self, image: np.ndarray, ok: bool, now: datetime) -> None:
        try:
            day_dir = self.directory / now.strftime("%Y-%m-%d")
            day_dir.mkdir(parents=True, exist_ok=True)
            path = day_dir / f"{now:%H%M%S}_{now.microsecond // 1000:03d}_{'ok' if ok else 'ng'}.png"
            write_image(path, image)
            LOGGER.info("saved %s", path)
            if self._pruned_on != now.date():
                self._prune(now.date())
        except Exception as exc:  # noqa: BLE001 - a full disk must not stop the line
            LOGGER.warning("saving picture failed: %s", exc)
        finally:
            with self._lock:
                self._pending = max(0, self._pending - 1)

    def _prune(self, today: date) -> None:
        self._pruned_on = today
        oldest = today - timedelta(days=self.keep_days - 1)
        for folder in self.directory.iterdir():
            try:
                day = datetime.strptime(folder.name, "%Y-%m-%d").date()
            except ValueError:
                continue  # not one of ours
            if folder.is_dir() and day < oldest:
                shutil.rmtree(folder, ignore_errors=True)
                LOGGER.info("deleted old pictures %s", folder)

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True)


class CameraPoseProvider:
    """PoseProvider for VisionCycle: Basler camera + screw_hole_detector."""

    def __init__(
        self,
        config: VisionConfig,
        camera: BaslerCamera,
        saver: ImageSaver | None = None,
        detect: Callable[[np.ndarray, DetectorConfig], list[Hole]] = detect_holes,
    ) -> None:
        self.config = config
        self.camera = camera
        self.saver = saver
        self.detect = detect

    def prepare(self) -> None:
        self._open()

    def _open(self) -> None:
        try:
            self.camera.open()
        except CameraError as exc:
            raise HardwareFailure(f"camera: {exc}") from exc

    def capture(self) -> np.ndarray:
        if not self.camera.is_open:  # closed after an earlier camera fault
            self._open()
        try:
            return self.camera.grab()
        except CameraError as exc:
            # Reconnect on the next trigger, e.g. after the cable was replugged.
            self.camera.close()
            raise HardwareFailure(f"camera: {exc}") from exc

    def locate(self, frame: np.ndarray) -> list[tuple[float, float]]:
        """Arm move to each hole in mm, in Pose order (plc.pose1_side)."""
        config = self.config
        try:
            holes = order_holes(self.detect(frame, config.detector), config.plc.pose1_side)
            poses = [config.arm_move_mm(hole.x, hole.y) for hole in holes]
            for x_mm, y_mm in poses:  # same check VisionCycle makes, to save the picture
                to_plc_int(x_mm, config.plc.position_unit_mm)
                to_plc_int(y_mm, config.plc.position_unit_mm)
        except DetectionError as exc:
            self._save(frame, ok=False)
            raise VisionFailure(str(exc), ErrorCode.NOT_FOUND) from exc
        except ValueError as exc:
            self._save(frame, ok=False)
            raise VisionFailure(str(exc), ErrorCode.INTERNAL) from exc
        except Exception:
            self._save(frame, ok=False)
            raise
        LOGGER.info(
            "holes (px, Pose order, pose1_side=%s): %s", config.plc.pose1_side,
            ", ".join(f"({h.x:.1f}, {h.y:.1f}) {h.method}" for h in holes),
        )
        self._save(frame, ok=True)
        return poses

    def _save(self, frame: np.ndarray, ok: bool) -> None:
        if self.saver is not None:
            self.saver.save(frame, ok)


def target_detection(config: TargetConfig) -> Callable[[np.ndarray, DetectorConfig], list[Hole]]:
    """Detection for --target: the printed ring/dot centre as the only hole."""
    return lambda frame, _detector: [detect_ring(frame, config).as_hole()]


# ---- command line ------------------------------------------------------------
def _load(path: str) -> VisionConfig | None:
    try:
        config = load_config(path)
    except (OSError, ValueError) as exc:
        LOGGER.error("invalid %s: %s", path, exc)
        return None
    if not config.calibration.calibrated:
        LOGGER.error("calibration.mm_per_pixel_x/y are not set in %s", path)
        return None
    return config


def _values_text(hole: Hole, config: VisionConfig) -> str:
    """What the PLC would get for this hole, in words."""
    values = robot_values(hole, config)
    if not values:
        return "robot.tool_offset_mm is not set: no arm move"
    text = f"arm move mm=({values['x_mm']}, {values['y_mm']})"
    if "x_plc" in values:
        return f"{text} plc=({values['x_plc']}, {values['y_plc']})"
    return (f"{text} OUTSIDE the PLC INT range at plc.position_unit_mm ="
            f" {config.plc.position_unit_mm}: the PLC would get ErrorCode={int(ErrorCode.INTERNAL)}")


def run(args: argparse.Namespace) -> int:
    setup_logging(args.log_dir)
    disable_console_quick_edit()
    config = _load(args.config)
    if config is None:
        return 2
    if config.robot.tool_offset_mm is None:
        LOGGER.error("robot.tool_offset_mm is not set in %s", args.config)
        return 2
    camera = BaslerCamera(config.camera)
    saver = ImageSaver(config.images)
    LOGGER.info(
        "start: pose1_side=%s, camera serial=%s, save pictures=%s in %s (Ctrl+C to stop)",
        config.plc.pose1_side, config.camera.serial_number or "(first found)",
        config.images.save, saver.directory,
    )
    LOGGER.info(
        "Pose X, Y = arm move along robot %s, %s (mm, 1 = %s mm); tool_offset_mm=%s",
        config.robot.image_x_axis[-1], config.robot.image_y_axis[-1],
        config.plc.position_unit_mm, config.robot.tool_offset_mm,
    )
    detect = detect_holes
    if args.target:
        LOGGER.warning("TARGET MODE: Pose1 is the centre of the printed ring/dot, not a screw hole")
        detect = target_detection(config.target)
    unit_mm = config.plc.position_unit_mm
    cycle = VisionCycle(
        OpcUaClient(args.opcua_config),
        CameraPoseProvider(config, camera, saver, detect=detect),
        unit_mm=unit_mm,
        wait_for_running=config.plc.wait_for_running,
    )
    try:
        cycle.run()
    except KeyboardInterrupt:
        LOGGER.info("stopped by user")
    finally:
        camera.close()
        saver.close()
    return 0


def snap(args: argparse.Namespace) -> int:
    """One picture and detection, printed and saved under --output. No PLC."""
    setup_logging()
    config = _load(args.config)
    if config is None:
        return 2
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"snap_{datetime.now():%Y%m%d_%H%M%S}"
    try:
        with BaslerCamera(config.camera) as camera:
            image = camera.grab()
    except CameraError as exc:
        LOGGER.error("camera: %s", exc)
        return 1
    if config.robot.rws_url:
        with AbbRwsReader(config.robot) as reader:
            try:
                print(f"robot {reader.read().as_text()}")
            except RobotPoseError as exc:
                print(f"robot position not read: {exc}")
    write_image(output / f"{stem}.png", image)
    print(f"picture {image.shape[1]} x {image.shape[0]} -> {output / f'{stem}.png'}")
    if args.target:
        return _snap_target(config, image, output / f"{stem}_target.png")
    try:
        holes = order_holes(detect_holes(image, config.detector), config.plc.pose1_side)
    except DetectionError as exc:
        print(f"no hole found: {exc}")
        return 1
    write_image(output / f"{stem}_detected.png", annotate(image, holes))
    for i, hole in enumerate(holes, 1):
        print(f"Pose{i}: px=({hole.x:.2f}, {hole.y:.2f}) {_values_text(hole, config)} {hole.method}")
    return 0


def _snap_target(config: VisionConfig, image: np.ndarray, annotated: Path) -> int:
    try:
        result = analyse_target(image, config.target)
    except DetectionError as exc:
        print(f"no target found: {exc}")
        return 1
    write_image(annotated, annotate_target(image, result, config.calibration))
    for line in describe(result, config.calibration):
        print(line)
    print(f"Pose1 (target centre A): {_values_text(result.ring.as_hole(), config)}")
    return 0


def show_cameras() -> int:
    try:
        cameras = list_cameras()
    except CameraError as exc:
        print(exc)
        return 1
    if not cameras:
        print("no camera found")
        return 1
    for camera in cameras:
        print(f"{camera.model}  serial={camera.serial_number}  ip={camera.ip_address}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(__doc__.splitlines()[2:]),
    )
    parser.add_argument("--config", default=str(CONFIG_PATH), help="configs/config.json")
    parser.add_argument("--opcua-config", default=str(OPCUA_CONFIG_PATH))
    parser.add_argument("--log-dir", default=str(LOG_DIR), help="daily log files go here")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-cameras", action="store_true", help="list cameras and exit")
    mode.add_argument("--snap", action="store_true", help="one picture + detection, no PLC")
    parser.add_argument("--output", default="results_snap", help="--snap output folder")
    parser.add_argument("--target", action="store_true",
                        help="printed calibration target instead of screw holes")
    args = parser.parse_args(argv)
    if args.list_cameras:
        return show_cameras()
    if args.snap:
        return snap(args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
