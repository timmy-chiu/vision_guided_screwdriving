"""Basler GigE camera through pypylon: one software-triggered BGR picture per grab().

Written for the a2A3536-9gcPRO (ace 2) and the acA2500-14gc (ace classic) used
for testing. The two name some features differently (ExposureTime vs
ExposureTimeAbs, Gain vs GainAbs); each setting tries the names in turn.

pypylon is imported on first use, so the rest of the program and the unit
tests run without it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np

from vision_config import CameraConfig

LOGGER = logging.getLogger("basler_camera")

# Feature names, ace 2 (SFNC) first, then ace classic GigE.
EXPOSURE_FEATURES = ("ExposureTime", "ExposureTimeAbs")
GAIN_FEATURES = ("Gain", "GainAbs")
BALANCE_FEATURES = ("BalanceRatio", "BalanceRatioAbs")

# Pictures taken per grab() while they arrive incomplete (lost GigE packets).
GRAB_ATTEMPTS = 3


class CameraError(RuntimeError):
    """No camera, camera busy or unplugged, a setting rejected, or a grab failed."""


class IncompletePicture(CameraError):
    """The camera answered but part of the picture was lost on the network."""


@dataclass(frozen=True)
class CameraInfo:
    model: str
    serial_number: str
    ip_address: str


def _load_pylon() -> tuple[Any, Any]:
    try:
        from pypylon import genicam, pylon
    except ImportError as exc:
        raise CameraError(
            f"cannot load pypylon ({exc}). Not installed: python -m pip install pypylon. "
            "'DLL load failed' with pypylon installed: Windows Smart App Control "
            "(application control policy) is blocking its DLLs"
        ) from exc
    return pylon, genicam


def _info(pylon_device: Any) -> CameraInfo:
    def text(getter: str) -> str:
        try:
            return str(getattr(pylon_device, getter)())
        except Exception:  # noqa: BLE001 - e.g. no IP on a USB device
            return ""

    return CameraInfo(text("GetModelName"), text("GetSerialNumber"), text("GetIpAddress"))


def list_cameras(pylon: Any | None = None) -> list[CameraInfo]:
    if pylon is None:
        pylon, _ = _load_pylon()
    return [_info(device) for device in pylon.TlFactory.GetInstance().EnumerateDevices()]


class BaslerCamera:
    def __init__(self, config: CameraConfig, *, pylon: Any = None, genicam: Any = None) -> None:
        """pylon/genicam: the pypylon modules, replaced by fakes in the unit tests."""
        self.config = config
        self._pylon = pylon
        self._genicam = genicam
        self._camera: Any = None
        self._converter: Any = None
        self.info: CameraInfo | None = None

    @property
    def is_open(self) -> bool:
        return self._camera is not None

    # ---- open / close ----------------------------------------------------
    def open(self) -> None:
        """Connect and set up software triggering. Raises CameraError."""
        if self.is_open:
            return
        if self._pylon is None:
            self._pylon, self._genicam = _load_pylon()
        pylon = self._pylon
        try:
            device = self._find_device()
            camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateDevice(device))
            camera.Open()
        except CameraError:
            raise
        except Exception as exc:  # noqa: BLE001 - pylon raises its own exception types
            raise CameraError(
                f"cannot open camera ({exc}); is it already open in pylon Viewer "
                "or another program?"
            ) from exc
        self._camera = camera
        try:
            self._configure()
            converter = pylon.ImageFormatConverter()
            converter.OutputPixelFormat = pylon.PixelType_BGR8packed
            converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned
            self._converter = converter
            camera.StartGrabbing(pylon.GrabStrategy_OneByOne)
        except Exception as exc:  # noqa: BLE001
            self.close()
            if isinstance(exc, CameraError):
                raise
            raise CameraError(f"camera setup failed: {exc}") from exc
        LOGGER.info(
            "camera open: %s serial %s %s", self.info.model, self.info.serial_number,
            self.info.ip_address,
        )

    def close(self) -> None:
        camera = self._camera
        if camera is None:
            return

        def trigger_off() -> None:
            # The camera keeps its settings after we leave: with the trigger still
            # on, pylon Viewer would stream nothing.
            self._set("TriggerSelector", "FrameStart")
            self._set("TriggerMode", "Off")

        for step in (camera.StopGrabbing, trigger_off, camera.Close, camera.DestroyDevice):
            try:
                step()
            except Exception as exc:  # noqa: BLE001 - camera may already be gone
                LOGGER.debug("camera %s ignored: %s", getattr(step, "__name__", step), exc)
        self._camera = None

    def _find_device(self) -> Any:
        devices = list(self._pylon.TlFactory.GetInstance().EnumerateDevices())
        found = [_info(device) for device in devices]
        wanted = self.config.serial_number
        if wanted is not None:
            for device, info in zip(devices, found):
                if info.serial_number == wanted.strip():
                    self.info = info
                    return device
            raise CameraError(
                f"camera serial {wanted} not found; cameras seen: "
                f"{[f'{i.model} {i.serial_number}' for i in found] or 'none'}"
            )
        if not devices:
            raise CameraError("no Basler camera found (check cable, power and network adapter IP)")
        if len(devices) > 1:
            LOGGER.warning(
                "%s cameras found, using %s %s; set camera.serial_number to choose",
                len(devices), found[0].model, found[0].serial_number,
            )
        self.info = found[0]
        return devices[0]

    # ---- settings ----------------------------------------------------------
    def _node(self, name: str) -> Any:
        """The feature if this camera has it and it is usable now, else None."""
        try:
            node = self._camera.GetNodeMap().GetNode(name)
        except Exception:  # noqa: BLE001 - pypylon raises for unknown names
            return None
        if node is None or not self._genicam.IsAvailable(node):
            return None
        return node

    def _set(self, name: str, value: Any, *, required: bool = True) -> bool:
        node = self._node(name)
        if node is None or not self._genicam.IsWritable(node):
            if required:
                raise CameraError(f"camera has no writable feature {name}")
            return False
        try:
            node.Value = value
        except Exception as exc:  # noqa: BLE001 - e.g. value out of range
            raise CameraError(f"camera rejected {name}={value!r}: {exc}") from exc
        return True

    def _set_first(self, names: tuple[str, ...], value: float, what: str) -> None:
        for name in names:
            if self._set(name, value, required=False):
                LOGGER.info("camera %s=%s", name, value)
                return
        raise CameraError(
            f"camera has none of {list(names)} to set {what}; set it to null in "
            "configs/config.json and adjust it in pylon Viewer, saved to a user set"
        )

    def _configure(self) -> None:
        config = self.config
        if config.user_set is not None:
            self._set("UserSetSelector", config.user_set)
            node = self._node("UserSetLoad")
            if node is None:
                raise CameraError("camera has no UserSetLoad")
            node.Execute()
            LOGGER.info("camera loaded %s", config.user_set)
        if config.pixel_format is not None:
            self._set("PixelFormat", config.pixel_format)
        if config.exposure_us is not None:
            self._set("ExposureAuto", "Off", required=False)
            self._set_first(EXPOSURE_FEATURES, float(config.exposure_us), "exposure_us")
        if config.gain_db is not None:
            self._set("GainAuto", "Off", required=False)
            self._set_first(GAIN_FEATURES, float(config.gain_db), "gain_db")
        if config.white_balance_rgb is not None:
            self._set("BalanceWhiteAuto", "Off", required=False)
            for color, ratio in zip(("Red", "Green", "Blue"), config.white_balance_rgb):
                self._set("BalanceRatioSelector", color)
                self._set_first(BALANCE_FEATURES, float(ratio), "white_balance_rgb")
        # One frame per software trigger: no stale free-running frames.
        self._set("AcquisitionMode", "Continuous", required=False)
        self._set("TriggerSelector", "FrameStart")
        self._set("TriggerMode", "On")
        self._set("TriggerSource", "Software")

    def settings(self) -> dict[str, float]:
        """Exposure (us), gain and white balance now in the camera, to see when
        they changed; features this camera does not have are left out."""
        if not self.is_open:
            return {}
        found: dict[str, float] = {}

        def read(key: str, names: tuple[str, ...]) -> None:
            for name in names:
                node = self._node(name)
                if node is not None:
                    found[key] = float(node.Value)
                    return

        try:
            read("exposure_us", EXPOSURE_FEATURES)
            read("gain", (*GAIN_FEATURES, "GainRaw"))
            for color in ("Red", "Green", "Blue"):
                if self._set("BalanceRatioSelector", color, required=False):
                    read(f"balance_{color.lower()}", BALANCE_FEATURES)
        except Exception as exc:  # noqa: BLE001 - for display only
            LOGGER.debug("camera settings not read: %s", exc)
        return found

    # ---- grab --------------------------------------------------------------
    def grab(self) -> np.ndarray:
        """Trigger one exposure and return it as a BGR uint8 array. Raises CameraError.

        A picture that arrives incomplete is taken again at once, up to
        GRAB_ATTEMPTS in all; other faults are raised straight away.
        """
        if not self.is_open:
            raise CameraError("camera is not open")
        for attempt in range(1, GRAB_ATTEMPTS + 1):
            try:
                return self._grab_once()
            except IncompletePicture as exc:
                if attempt == GRAB_ATTEMPTS:
                    raise IncompletePicture(f"{exc} ({attempt} pictures in a row)") from exc
                LOGGER.warning(
                    "picture %s of %s incomplete, taking it again (check camera cable and "
                    "switch if this keeps happening): %s", attempt, GRAB_ATTEMPTS, exc,
                )
        raise AssertionError("unreachable")

    def _grab_once(self) -> np.ndarray:
        pylon = self._pylon
        timeout = self.config.grab_timeout_ms
        camera = self._camera
        try:
            self._drain()
            if not camera.WaitForFrameTriggerReady(timeout, pylon.TimeoutHandling_Return):
                raise CameraError(f"camera not ready for a trigger within {timeout} ms")
            camera.ExecuteSoftwareTrigger()
            result = camera.RetrieveResult(timeout, pylon.TimeoutHandling_Return)
        except CameraError:
            raise
        except Exception as exc:  # noqa: BLE001 - e.g. camera unplugged
            raise CameraError(f"grab failed: {exc}") from exc
        if result is None or not result.IsValid():
            raise CameraError(f"no picture within grab_timeout_ms={timeout}")
        try:
            if not result.GrabSucceeded():
                raise IncompletePicture(
                    f"grab failed: 0x{result.GetErrorCode():X} {result.GetErrorDescription()}"
                )
            image = np.array(self._converter.Convert(result).GetArray(), dtype=np.uint8)
        except CameraError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CameraError(f"picture conversion failed: {exc}") from exc
        finally:
            result.Release()
        if image.ndim != 3 or image.shape[2] != 3:
            raise CameraError(f"unexpected picture shape {image.shape}, expected BGR")
        return image

    def _drain(self) -> None:
        """Drop a picture left over from an earlier timed-out grab."""
        while True:
            result = self._camera.RetrieveResult(0, self._pylon.TimeoutHandling_Return)
            if result is None or not result.IsValid():
                return
            LOGGER.warning("dropped a stale picture from the camera queue")
            result.Release()

    def __enter__(self) -> BaslerCamera:
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
