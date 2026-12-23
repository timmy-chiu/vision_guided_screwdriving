"""Calibration window: live picture, and after each shot the centre of the
printed ring/dot, the ink mark and the robot position.

Left: live camera picture with a cross at the picture centre. Right: the last
shot with the result drawn in. Enter or the button takes a shot. Every shot
where the circle was found is saved exactly like calibration_capture.py --target
does (picture, annotated picture, one row of samples.csv), so
calibration_capture.py --fit reads it.

Robot position: read from the controller when robot.rws_url is set in
configs/config.json; otherwise X Y [Z EZ EY EX] can be typed in.

Close pylon Viewer first: only one program can use the camera.

  python calibration_gui.py [--output results_calibration]
"""

from __future__ import annotations

import argparse
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from basler_camera import BaslerCamera, CameraError
from calibration_capture import (
    RobotMoved,
    SampleFolder,
    parse_typed_pose,
    picture_with_pose,
    pose_values,
)
from robot_pose import AbbRwsReader, RobotPose, RobotPoseError
from screw_hole_detector import DetectionError
from target_detector import TargetResult, analyse_target, annotate_target, offset_um
from vision_config import CONFIG_PATH, VisionConfig, load_config
from vision_cycle import setup_logging

LOGGER = logging.getLogger("calibration_gui")
CAMERA_RETRY_S = 2.0
ROBOT_POLL_S = 0.5
ROBOT_RETRY_S = 5.0  # after a failed read, which can take seconds to time out
SETTINGS_POLL_S = 2.0
UI_POLL_MS = 40
_CROSS = (0, 200, 255)


# ---- without a window (unit tested) ---------------------------------------------
@dataclass(frozen=True)
class Shot:
    image: np.ndarray  # what to show: annotated, or the plain picture when nothing was found
    result: TargetResult | None
    pose: list[float | None]
    number: int | None  # sample number; None when not saved
    error: str = ""


def take_shot(
    camera: Any,
    read_pose: Callable[[], RobotPose | None],
    typed: Sequence[float | None] | None,
    folder: SampleFolder,
    config: VisionConfig,
) -> Shot:
    """One picture with the robot position, analysed and saved. The typed
    position is used when the robot gives none. Raises CameraError, RobotMoved."""
    image, read = picture_with_pose(camera, read_pose)
    pose = pose_values(read) if read is not None else list(typed or [None] * 6)
    try:
        result = analyse_target(image, config.target)
    except (DetectionError, cv2.error) as exc:
        return Shot(image, None, pose, None, str(exc))
    annotated = annotate_target(image, result, config.calibration)
    number = folder.add(image, pose, [result.ring.as_hole()], result.mark, annotated)
    return Shot(annotated, result, pose, number)


def shot_lines(shot: Shot, size: tuple[int, int], config: VisionConfig) -> list[str]:
    """The result in words; size = (width, height) of the picture."""
    if shot.result is None:
        return ["找不到圓，這張沒有存。", shot.error]
    result, calibration = shot.result, config.calibration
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
    events as (kind, value): live, status, settings, shot, message."""

    def __init__(self, config: VisionConfig, robot: RobotMonitor, folder_root: str | Path,
                 camera: Any = None) -> None:
        super().__init__(name="camera", daemon=True)
        self.config = config
        self.robot = robot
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
            shot = take_shot(
                self.camera, self.robot.read_if_connected, typed, self._folder, self.config
            )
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
        self._shot_image: np.ndarray | None = None
        self._drawn_box: tuple[int, int] | None = None
        self._photos: dict[str, Any] = {}  # tkinter drops pictures nobody references
        self._waiting = False

        root.title("校正：圓心與手臂座標")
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
        self.button = ttk.Button(left, text="拍照（Enter）", command=self.take, takefocus=False)
        self.button.grid(row=0, column=0, sticky="ew", ipady=8)
        arm = ttk.LabelFrame(left, text="手臂座標（目前）")
        arm.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.arm = tk.StringVar()
        ttk.Label(arm, textvariable=self.arm, justify="left", wraplength=680).pack(
            anchor="w", padx=8, pady=6)
        self.typed = tk.StringVar()
        if not robot.configured:
            row = ttk.Frame(arm)
            row.pack(fill="x", padx=8, pady=(0, 8))
            ttk.Label(row, text="手動輸入 X Y [Z EZ EY EX]：").pack(side="left")
            ttk.Entry(row, textvariable=self.typed).pack(side="left", fill="x", expand=True)
        columns = (("number", "#", 45), ("x", "圓心 x (px)", 110), ("y", "圓心 y (px)", 110),
                   ("robot_x", "手臂 X (mm)", 120), ("robot_y", "手臂 Y (mm)", 120),
                   ("offset", "B − A (µm)", 150))
        self.table = ttk.Treeview(left, columns=[c[0] for c in columns], show="headings",
                                  height=5, takefocus=False)
        for name, title, width in columns:
            self.table.heading(name, text=title)
            self.table.column(name, width=width, anchor="e")
        self.table.grid(row=2, column=0, sticky="ew", pady=(8, 0))

        right = ttk.LabelFrame(root, text="這次拍照的結果")
        right.grid(row=2, column=1, sticky="nsew", padx=(5, 10), pady=8)
        self.result = tk.StringVar(value="還沒拍照")
        ttk.Label(right, textvariable=self.result, justify="left", wraplength=720).pack(
            anchor="nw", padx=8, pady=6)

        root.bind("<Return>", lambda _event: self.take())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self._poll()

    def take(self) -> None:
        if self._waiting:
            return
        typed, text = None, self.typed.get().strip()
        if text:
            try:
                typed = parse_typed_pose(text)
            except ValueError:
                self.result.set("手動輸入的手臂座標格式不對：要 2 到 6 個數字，例如 512.300 -140.250")
                return
        if self.worker.request_shot(typed):
            self._waiting = True
            self.button.state(["disabled"])
            self.result.set("拍照中…")

    def _shot_done(self) -> None:
        self._waiting = False
        self.button.state(["!disabled"])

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
                self._shot_done()
                self.result.set(value)
            elif kind == "shot":
                self._shot_done()
                self._add_shot(*value)
        if not self.robot.configured:
            self.arm.set("沒有設定手臂（configs/config.json 的 robot.rws_url）")
        elif self.robot.pose is not None:
            self.arm.set("\n".join(pose_lines(pose_values(self.robot.pose))))
        else:
            self.arm.set(f"手臂未連線  {self.robot.error}")
        self._after = self.root.after(UI_POLL_MS, self._poll)

    def _add_shot(self, shot: Shot, folder: Path) -> None:
        self._shot_image = shot.image
        self._draw_shot()
        height, width = shot.image.shape[:2]
        lines = shot_lines(shot, (width, height), self.config)
        if any(value is not None for value in shot.pose):
            lines.append("手臂   " + pose_lines(shot.pose)[0])
        else:
            lines.append("手臂   沒有座標")
        if shot.number is not None:
            lines.append(f"已存第 {shot.number} 筆：{folder}")
            um = offset_um(shot.result, self.config.calibration)
            x, y = shot.pose[:2]
            self.table.insert("", 0, values=(
                shot.number, f"{shot.result.ring.x:.2f}", f"{shot.result.ring.y:.2f}",
                "—" if x is None else f"{x:.3f}", "—" if y is None else f"{y:.3f}",
                "—" if um is None else f"{um[0]:+.1f}, {um[1]:+.1f}",
            ))
            self.typed.set("")  # so the next shot cannot keep an old position
        self.result.set("\n".join(lines))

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
    args = parser.parse_args(argv)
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
    worker = CameraWorker(config, robot, args.output)
    CalibrationWindow(root, worker, robot, config)
    robot.start()
    worker.start()
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
