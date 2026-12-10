"""Flow test without camera or algorithm: answer every PLC trigger with fixed poses.

Edit configs/test_config.json while it runs; the file is re-read on every trigger.
  pose_count        1 or 2 -> valid result with the first N poses (mm)
                    0      -> invalid result with error_code (simulates "no holes")
  process_delay_ms  simulated processing time
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from opcua_io import MAX_POSES, OpcUaClient
from vision_cycle import (
    ErrorCode,
    VisionCycle,
    VisionFailure,
    disable_console_quick_edit,
    setup_logging,
)

PROJECT_DIR = Path(__file__).resolve().parent
TEST_CONFIG_PATH = PROJECT_DIR / "configs" / "test_config.json"
LOG_DIR = PROJECT_DIR / "logs"
LOGGER = logging.getLogger("flow_test")


@dataclass(frozen=True)
class FlowTestConfig:
    opcua_config: Path
    pose_count: int
    poses: tuple[tuple[float, float], ...]
    error_code: int
    process_delay_ms: int


def load_test_config(path: str | Path = TEST_CONFIG_PATH) -> FlowTestConfig:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    poses = tuple((float(p["x"]), float(p["y"])) for p in data.get("poses", []))
    pose_count = int(data.get("pose_count", len(poses)))
    if not 0 <= pose_count <= MAX_POSES:
        raise ValueError(f"pose_count must be 0..{MAX_POSES}, got {pose_count}")
    if pose_count > len(poses):
        raise ValueError(f"pose_count={pose_count} but only {len(poses)} poses are listed")
    error_code = int(data.get("error_code", ErrorCode.NOT_FOUND))
    if pose_count == 0 and error_code == ErrorCode.OK:
        raise ValueError("pose_count=0 needs a non-zero error_code")

    opcua_config = Path(str(data.get("opcua_config", "opcua_nodes.json")))
    if not opcua_config.is_absolute():
        opcua_config = config_path.parent / opcua_config
    return FlowTestConfig(
        opcua_config=opcua_config,
        pose_count=pose_count,
        poses=poses,
        error_code=error_code,
        process_delay_ms=max(0, int(data.get("process_delay_ms", 0))),
    )


class FixedPoseProvider:
    def __init__(self, config_path: str | Path = TEST_CONFIG_PATH) -> None:
        self.config_path = Path(config_path)

    def prepare(self) -> None:
        load_test_config(self.config_path)  # fail early on a broken config

    def capture(self) -> FlowTestConfig:
        """Stands in for the camera: snapshot the test config for this trigger."""
        try:
            return load_test_config(self.config_path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise VisionFailure(f"test config error: {exc}", ErrorCode.INTERNAL) from exc

    def locate(self, frame: FlowTestConfig) -> list[tuple[float, float]]:
        time.sleep(frame.process_delay_ms / 1000)
        if frame.pose_count == 0:
            raise VisionFailure("simulated: no holes found", frame.error_code)
        return list(frame.poses[: frame.pose_count])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(TEST_CONFIG_PATH))
    parser.add_argument("--log-dir", default=str(LOG_DIR), help="daily log files go here")
    args = parser.parse_args()

    setup_logging(args.log_dir)
    disable_console_quick_edit()
    config = load_test_config(args.config)
    LOGGER.info(
        "fixed poses: pose_count=%s poses=%s (Ctrl+C to stop)",
        config.pose_count, list(config.poses[: config.pose_count]),
    )
    cycle = VisionCycle(OpcUaClient(config.opcua_config), FixedPoseProvider(args.config))
    try:
        cycle.run()
    except KeyboardInterrupt:
        LOGGER.info("stopped by user")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
