"""PLC trigger loop: CCDTrigger=1 -> capture -> CCDTrigger=0 -> locate -> VisionResult.

Handshake with the PLC:
  1. PLC sets CCDTrigger=1 (only acted on while Equipment_status is RUNNING,
     unless plc.wait_for_running is false).
  2. PC takes the picture, then writes CCDTrigger=0.
  3. PC locates the holes, writes VisionResult and sets Valid=True last.
  4. PLC reads the result and clears Valid to 0.

The loop does not know how holes are located. It asks a PoseProvider, so the
fixed-pose test runner and the real camera + detector share the same flow.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any, Protocol, Sequence

from opcua_io import (
    MAX_POSES,
    EquipmentStatus,
    Heartbeat,
    OpcUaClient,
    clear_result,
    commit_result,
    to_plc_int,
)
from vision_config import DEFAULT_POSITION_UNIT_MM

LOGGER = logging.getLogger("vision_cycle")


class ErrorCode(IntEnum):
    """VisionResult.ErrorCode values."""

    OK = 0
    NOT_FOUND = 1  # 找不到螺絲孔
    HARDWARE = 2   # 相機等硬體異常
    INTERNAL = 9   # 其他未預期錯誤（設定錯誤、座標超出 INT 範圍等）


class VisionFailure(Exception):
    """No usable result for this trigger; CCD status stays RUNNING."""

    def __init__(self, message: str, error_code: int = ErrorCode.NOT_FOUND) -> None:
        super().__init__(message)
        self.error_code = int(error_code)


class HardwareFailure(VisionFailure):
    """Camera or other hardware fault; CCD status becomes ERROR."""

    def __init__(self, message: str, error_code: int = ErrorCode.HARDWARE) -> None:
        super().__init__(message, error_code)


class PoseProvider(Protocol):
    def prepare(self) -> None:
        """Open hardware once before reporting RUNNING. Raise HardwareFailure on fault."""

    def capture(self) -> Any:
        """Take one picture; the result is passed to locate() unchanged."""

    def locate(self, frame: Any) -> Sequence[tuple[float, float]]:
        """Return Pose X, Y in mm of 1..2 holes, in Pose[0], Pose[1] order."""


@dataclass(frozen=True)
class CycleResult:
    poses_mm: tuple[tuple[float, float], ...] = ()
    error_code: int = ErrorCode.OK

    @property
    def ok(self) -> bool:
        return self.error_code == ErrorCode.OK


class VisionCycle:
    def __init__(
        self,
        client: OpcUaClient,
        provider: PoseProvider,
        *,
        unit_mm: float = DEFAULT_POSITION_UNIT_MM,
        wait_for_running: bool = True,
        heartbeat_interval_seconds: float = 1.0,
    ) -> None:
        """unit_mm: Pose X/Y are written as INT counts of this many mm
        (plc.position_unit_mm in configs/config.json).
        wait_for_running: hold a trigger until the PLC is RUNNING; False
        ignores Equipment_status (plc.wait_for_running, tests only)."""
        self.client = client
        self.provider = provider
        self.unit_mm = unit_mm
        self.wait_for_running = wait_for_running
        self.heartbeat = Heartbeat(client, heartbeat_interval_seconds)
        self.cycle_count = 0
        self.pending: CycleResult | None = None
        self.ccd_status: EquipmentStatus | None = None
        self.prepared = False
        self.cleared = False
        self._trigger_held = False  # trigger seen while PLC not RUNNING (log once)

    # ---- one step, used by run() and by the unit tests -------------------
    def poll_once(self) -> CycleResult | None:
        """Read the PLC once; on CCDTrigger=1 while PLC is RUNNING (or whatever
        its status with wait_for_running off), process and commit."""
        if self.pending is not None:
            self._commit(self.pending)

        if int(self.client.read("ccd_trigger")) != 1:
            self._trigger_held = False
            return None
        if self.wait_for_running:
            plc_status = int(self.client.read("equipment_status"))
            if plc_status != EquipmentStatus.RUNNING:
                if not self._trigger_held:
                    LOGGER.info("CCDTrigger=1 but PLC status=%s, waiting for RUNNING", plc_status)
                    self._trigger_held = True
                return None
        self._trigger_held = False

        self.cycle_count += 1
        started = time.perf_counter()
        frame, failure = self._capture()
        self.client.write("ccd_trigger", 0)  # picture taken
        result, status = failure or self._locate(frame)
        LOGGER.info(
            "cycle %s: poses=%s ErrorCode=%s (%.0f ms)",
            self.cycle_count, list(result.poses_mm), result.error_code,
            (time.perf_counter() - started) * 1000,
        )
        self.pending = result
        self._set_status(status)
        self._commit(result)
        return result

    def _capture(self) -> tuple[Any, tuple[CycleResult, EquipmentStatus] | None]:
        try:
            return self.provider.capture(), None
        except Exception as exc:  # noqa: BLE001 - reported to the PLC as a result
            return None, self._failure(exc)

    def _locate(self, frame: Any) -> tuple[CycleResult, EquipmentStatus]:
        """Locate holes; returns the result and the CCD status it implies. No PLC I/O."""
        try:
            poses = tuple((float(x), float(y)) for x, y in self.provider.locate(frame))
            if not 1 <= len(poses) <= MAX_POSES:
                raise VisionFailure(
                    f"provider returned {len(poses)} poses, expected 1..{MAX_POSES}",
                    ErrorCode.INTERNAL,
                )
            for x, y in poses:
                try:
                    to_plc_int(x, self.unit_mm), to_plc_int(y, self.unit_mm)
                except ValueError as exc:
                    raise VisionFailure(str(exc), ErrorCode.INTERNAL) from exc
        except Exception as exc:  # noqa: BLE001 - one bad cycle must not stop the line
            return self._failure(exc)
        return CycleResult(poses), EquipmentStatus.RUNNING

    def _failure(self, exc: Exception) -> tuple[CycleResult, EquipmentStatus]:
        if isinstance(exc, HardwareFailure):
            LOGGER.error("cycle %s hardware failure: %s", self.cycle_count, exc)
            return CycleResult(error_code=exc.error_code), EquipmentStatus.ERROR
        if isinstance(exc, VisionFailure):
            LOGGER.warning("cycle %s no result (code %s): %s", self.cycle_count, exc.error_code, exc)
            return CycleResult(error_code=exc.error_code), EquipmentStatus.RUNNING
        LOGGER.error("cycle %s unexpected error", self.cycle_count, exc_info=exc)
        return CycleResult(error_code=ErrorCode.INTERNAL), EquipmentStatus.RUNNING

    def _commit(self, result: CycleResult) -> None:
        commit_result(
            self.client,
            poses_mm=result.poses_mm,
            error_code=result.error_code,
            unit_mm=self.unit_mm,
        )
        self.pending = None
        LOGGER.info(
            "committed Valid=True PoseCount=%s ErrorCode=%s",
            len(result.poses_mm), result.error_code,
        )

    def _set_status(self, status: EquipmentStatus, *, force: bool = False) -> None:
        """Write CCD_Equipment_status when it changes (or on reconnect, force)."""
        if not force and status == self.ccd_status:
            return
        if status != self.ccd_status:
            LOGGER.info("CCD_Equipment_status -> %s %s", int(status), status.name)
        # Remember the desired value first so a failed write is repeated after reconnect.
        self.ccd_status = status
        self.client.write("ccd_equipment_status", int(status))

    # ---- long-running loop -----------------------------------------------
    def _ensure_ready(self) -> None:
        if not self.client.connected:
            self.client.connect()
            LOGGER.info("connected to %s", self.client.config.connection.endpoint)
            if self.ccd_status is not None:
                self._set_status(self.ccd_status, force=True)
        if not self.prepared:
            self._set_status(EquipmentStatus.HOMING)
            if not self.cleared:
                self.clear_points()
            try:
                self.provider.prepare()
            except HardwareFailure:
                self._set_status(EquipmentStatus.ERROR)
                raise
            self.prepared = True
            self._set_status(EquipmentStatus.RUNNING)

    def clear_points(self) -> None:
        """Startup reset: zero every VisionResult point, Valid=False.

        CCDTrigger is left alone: a trigger the PLC raised while this program
        was down is still served once the PLC is RUNNING.
        """
        clear_result(self.client)
        self.pending = None
        self.cleared = True
        LOGGER.info("cleared VisionResult to 0")

    def run(self, stop_event: threading.Event | None = None) -> None:
        stop = stop_event or threading.Event()
        poll_s = self.client.config.polling_interval_ms / 1000
        reconnect_s = self.client.config.reconnect_interval_ms / 1000
        if not self.wait_for_running:
            LOGGER.warning(
                "TEST SETTING plc.wait_for_running=false: triggers are served "
                "whatever the PLC Equipment_status is"
            )
        self.heartbeat.start()
        try:
            while not stop.is_set():
                try:
                    self._ensure_ready()
                    self.poll_once()
                except HardwareFailure as exc:
                    LOGGER.error("prepare failed, retrying in %.1f s: %s", reconnect_s, exc)
                    stop.wait(reconnect_s)
                    continue
                except Exception as exc:  # noqa: BLE001 - reconnect on any OPC UA fault
                    # TimeoutError has an empty message: log the type as well.
                    LOGGER.error(
                        "OPC UA error, reconnecting in %.1f s: %s: %s",
                        reconnect_s, type(exc).__name__, exc,
                    )
                    self._safe_disconnect()
                    stop.wait(reconnect_s)
                    continue
                stop.wait(poll_s)
        finally:
            self.heartbeat.stop()
            if self.client.connected:
                try:
                    self._set_status(EquipmentStatus.STOPPED)
                except Exception as exc:  # noqa: BLE001
                    LOGGER.warning("failed to report STOPPED: %s", exc)
            self._safe_disconnect()

    def _safe_disconnect(self) -> None:
        try:
            self.client.disconnect()
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("disconnect error ignored: %s", exc)


def setup_logging(log_dir: str | Path | None = None, keep_days: int = 30) -> None:
    """Log to the console and, with log_dir, to a file rotated at midnight."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        handlers.append(TimedRotatingFileHandler(
            log_path / "vision.log", when="midnight", backupCount=keep_days, encoding="utf-8",
        ))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)-7s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=handlers,
    )
    # asyncua logs every endpoint (with full server certificates) at INFO on
    # each connect; keep only its warnings and errors.
    logging.getLogger("asyncua").setLevel(logging.WARNING)


def disable_console_quick_edit() -> None:
    """Stop a mouse click in the Windows console window from pausing the program.

    With QuickEdit on, selecting text in a classic console freezes every write
    to it, which stalls the PLC loop until someone presses a key.
    """
    if sys.platform != "win32":
        return
    import ctypes

    kernel32 = ctypes.windll.kernel32
    std_input = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
    mode = ctypes.c_uint32()
    if not kernel32.GetConsoleMode(std_input, ctypes.byref(mode)):
        return  # no console (e.g. output redirected)
    enable_quick_edit, enable_extended_flags = 0x0040, 0x0080
    kernel32.SetConsoleMode(std_input, (mode.value & ~enable_quick_edit) | enable_extended_flags)
