"""PLC trigger loop: a change of PLC Number -> locate holes -> write VisionResult.

The loop does not know how holes are located. It asks a PoseProvider, so the
fixed-pose test runner and the real camera + detector share the same flow.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Protocol, Sequence

from opcua_io import MAX_POSES, EquipmentStatus, Heartbeat, OpcUaClient, commit_result, to_plc_int

LOGGER = logging.getLogger("vision_cycle")


class ErrorCode(IntEnum):
    """VisionResult.ErrorCode values."""

    OK = 0
    NOT_FOUND = 1  # 找不到螺絲孔
    HARDWARE = 2   # 相機等硬體異常
    INTERNAL = 9   # 其他未預期錯誤（設定錯誤、座標超出 INT 範圍等）


class VisionFailure(Exception):
    """No usable result for this trigger; CCD status stays STARTED."""

    def __init__(self, message: str, error_code: int = ErrorCode.NOT_FOUND) -> None:
        super().__init__(message)
        self.error_code = int(error_code)


class HardwareFailure(VisionFailure):
    """Camera or other hardware fault; CCD status becomes ERROR."""

    def __init__(self, message: str, error_code: int = ErrorCode.HARDWARE) -> None:
        super().__init__(message, error_code)


class PoseProvider(Protocol):
    def prepare(self) -> None:
        """Open hardware once before reporting STARTED. Raise HardwareFailure on fault."""

    def locate(self, number: int) -> Sequence[tuple[float, float]]:
        """Return 1..2 hole positions (X, Y) in mm, left to right."""


@dataclass(frozen=True)
class CycleResult:
    number: int
    valid: bool
    poses_mm: tuple[tuple[float, float], ...] = ()
    error_code: int = ErrorCode.OK


class VisionCycle:
    def __init__(
        self,
        client: OpcUaClient,
        provider: PoseProvider,
        *,
        heartbeat_interval_seconds: float = 1.0,
    ) -> None:
        self.client = client
        self.provider = provider
        self.heartbeat = Heartbeat(client, heartbeat_interval_seconds)
        self.last_number: int | None = None
        self.pending: CycleResult | None = None
        self.ccd_status: EquipmentStatus | None = None
        self.prepared = False
        self.cleared = False

    # ---- one step, used by run() and by the unit tests -------------------
    def poll_once(self) -> CycleResult | None:
        """Read the PLC once; on a new Number while PLC is STARTED, process and commit."""
        if self.pending is not None:
            self._commit(self.pending)

        plc_status = int(self.client.read("equipment_status"))
        number = int(self.client.read("number"))
        if self.last_number is None:
            self.last_number = number
            LOGGER.info("initial PLC Number=%s, waiting for change", number)
            return None
        if number == self.last_number:
            return None
        self.last_number = number
        if plc_status != EquipmentStatus.STARTED:
            LOGGER.info("Number changed to %s but PLC status=%s, ignored", number, plc_status)
            return None

        result, status = self._process(number)
        self.pending = result
        self._set_status(status)
        self._commit(result)
        return result

    def _process(self, number: int) -> tuple[CycleResult, EquipmentStatus]:
        """Locate holes; returns the result and the CCD status it implies. No PLC I/O."""
        started = time.perf_counter()
        try:
            poses = tuple((float(x), float(y)) for x, y in self.provider.locate(number))
            if not 1 <= len(poses) <= MAX_POSES:
                raise VisionFailure(
                    f"provider returned {len(poses)} poses, expected 1..{MAX_POSES}",
                    ErrorCode.INTERNAL,
                )
            for x, y in poses:
                try:
                    to_plc_int(x), to_plc_int(y)
                except ValueError as exc:
                    raise VisionFailure(str(exc), ErrorCode.INTERNAL) from exc
        except HardwareFailure as exc:
            LOGGER.error("Number=%s hardware failure: %s", number, exc)
            return CycleResult(number, False, error_code=exc.error_code), EquipmentStatus.ERROR
        except VisionFailure as exc:
            LOGGER.warning("Number=%s no result (code %s): %s", number, exc.error_code, exc)
            return CycleResult(number, False, error_code=exc.error_code), EquipmentStatus.STARTED
        except Exception:  # noqa: BLE001 - one bad cycle must not stop the line
            LOGGER.exception("Number=%s unexpected error", number)
            return CycleResult(number, False, error_code=ErrorCode.INTERNAL), EquipmentStatus.STARTED

        elapsed_ms = (time.perf_counter() - started) * 1000
        LOGGER.info("Number=%s poses=%s (%.0f ms)", number, list(poses), elapsed_ms)
        return CycleResult(number, True, poses), EquipmentStatus.STARTED

    def _commit(self, result: CycleResult) -> None:
        commit_result(
            self.client,
            number=result.number,
            valid=result.valid,
            poses_mm=result.poses_mm,
            error_code=result.error_code,
        )
        self.pending = None
        LOGGER.info(
            "committed Number=%s valid=%s PoseCount=%s ErrorCode=%s",
            result.number, result.valid, len(result.poses_mm), result.error_code,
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
            self._set_status(EquipmentStatus.STARTED)

    def clear_points(self) -> None:
        """Startup reset: zero every VisionResult point and PLC Number.

        Number 0 becomes the baseline, so the PLC's next count (1) triggers.
        """
        with self.client.lock:
            commit_result(self.client, number=0, valid=False)
            self.client.write("number", 0)
        self.last_number = 0
        self.pending = None
        self.cleared = True
        LOGGER.info("cleared VisionResult and Number to 0")

    def run(self, stop_event: threading.Event | None = None) -> None:
        stop = stop_event or threading.Event()
        poll_s = self.client.config.polling_interval_ms / 1000
        reconnect_s = self.client.config.reconnect_interval_ms / 1000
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
                    LOGGER.error("OPC UA error, reconnecting in %.1f s: %s", reconnect_s, exc)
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


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)-7s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
