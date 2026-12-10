"""OPC UA communication with the PLC (Vision::VisionIO points).

PLC -> PC: Equipment_status, CCDTrigger (PLC sets 1 to take a photo; PC clears to 0).
PC -> PLC: CCD_Equipment_status, CCD_Heartbeat, VisionResult
           (PC sets Valid=True when done; PLC clears it after reading).
"""

from __future__ import annotations

import argparse
import json
import logging
import struct
import threading
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from enum import IntEnum
from pathlib import Path
from typing import Any, Sequence

OPCUA_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "opcua_nodes.json"
LOGGER = logging.getLogger("opcua_io")


class EquipmentStatus(IntEnum):
    """Shared by Equipment_status (PLC) and CCD_Equipment_status (vision PC)."""

    STOPPED = 0  # 停止
    RUNNING = 1  # 運行
    HOMING = 2   # 復歸
    ERROR = 3    # 異常


MAX_POSES = 2
INT16_MIN, INT16_MAX = -32768, 32767
# data_type of a node holding the PLC's OPCUA_Pose_typ[] array (X, Y: INT).
POSE_ARRAY_TYPE = "PoseArray"
_POSE_STRUCT = struct.Struct("<hh")


@dataclass(frozen=True)
class OpcUaConnectionConfig:
    endpoint: str
    username: str = ""
    password: str = ""
    timeout_seconds: float = 4.0


@dataclass(frozen=True)
class OpcUaNodeConfig:
    node_id: str
    data_type: str


@dataclass(frozen=True)
class OpcUaConfig:
    connection: OpcUaConnectionConfig
    polling_interval_ms: int
    reconnect_interval_ms: int
    nodes: dict[str, OpcUaNodeConfig]

    def node(self, key: str) -> OpcUaNodeConfig:
        try:
            return self.nodes[key.lower()]
        except KeyError as exc:
            known = ", ".join(sorted(self.nodes))
            raise KeyError(f"unknown OPC UA node key: {key}; known: {known}") from exc


def load_opcua_config(path: str | Path = OPCUA_CONFIG_PATH) -> OpcUaConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise RuntimeError(f"{config_path} must contain a JSON object")

    connection = data.get("connection", {})
    endpoint = str(connection.get("endpoint", "")).strip()
    if not endpoint:
        raise RuntimeError("OPC UA connection.endpoint is required")

    nodes: dict[str, OpcUaNodeConfig] = {}
    for key, raw in data.get("nodes", {}).items():
        node_id = str(raw.get("node_id", "")).strip()
        data_type = str(raw.get("data_type", "")).strip()
        if not node_id or not data_type:
            raise RuntimeError(f"OPC UA node {key!r} requires node_id and data_type")
        nodes[str(key).lower()] = OpcUaNodeConfig(node_id=node_id, data_type=data_type)

    polling = data.get("polling", {})
    return OpcUaConfig(
        connection=OpcUaConnectionConfig(
            endpoint=endpoint,
            username=str(connection.get("username", "") or ""),
            password=str(connection.get("password", "") or ""),
            timeout_seconds=float(connection.get("timeout_seconds", 4.0)),
        ),
        polling_interval_ms=int(polling.get("interval_ms", 50)),
        reconnect_interval_ms=int(polling.get("reconnect_interval_ms", 1000)),
        nodes=nodes,
    )


class OpcUaClient:
    """Thin, thread-safe wrapper around asyncua (sync API) using config node keys."""

    def __init__(self, config: OpcUaConfig | str | Path = OPCUA_CONFIG_PATH) -> None:
        self.config = load_opcua_config(config) if isinstance(config, (str, Path)) else config
        self._client: Any = None
        self._nodes: dict[str, Any] = {}
        self._encoding_ids: dict[str, Any] = {}
        self.lock = threading.RLock()

    @property
    def connected(self) -> bool:
        return self._client is not None

    def connect(self) -> None:
        # asyncua (not the unmaintained python-opcua): the PLC requires
        # Aes128_Sha256_RsaOaep to encrypt the password, which only asyncua supports.
        from asyncua.sync import Client

        with self.lock:
            if self._client is not None:
                return
            conn = self.config.connection
            client = Client(conn.endpoint, timeout=conn.timeout_seconds)
            if conn.username:
                client.set_user(conn.username)
            if conn.password:
                client.set_password(conn.password)
            try:
                client.connect()
            except Exception:
                # The sync wrapper owns a background event-loop thread; stop it
                # so each failed reconnect attempt does not leak one.
                try:
                    client.disconnect()
                except Exception:  # noqa: BLE001 - already failing
                    pass
                raise
            self._client = client
            self._nodes.clear()
            self._encoding_ids.clear()

    def disconnect(self) -> None:
        with self.lock:
            client, self._client = self._client, None
            self._nodes.clear()
            if client is not None:
                client.disconnect()

    def __enter__(self) -> "OpcUaClient":
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.disconnect()

    def read(self, key: str) -> Any:
        with self.lock:
            value = self._node(key).read_value()
        if self.config.node(key).data_type == POSE_ARRAY_TYPE:
            return [_POSE_STRUCT.unpack(item.Body) for item in value]
        return value

    def write(self, key: str, value: Any) -> None:
        from asyncua import ua

        node_config = self.config.node(key)
        with self.lock:
            if node_config.data_type == POSE_ARRAY_TYPE:
                variant = self._pose_array_variant(key, value)
            else:
                try:
                    variant_type = getattr(ua.VariantType, node_config.data_type)
                except AttributeError as exc:
                    raise RuntimeError(
                        f"unsupported OPC UA data_type {node_config.data_type!r} for {key}"
                    ) from exc
                variant = ua.Variant(value, variant_type)
            # B&R servers reject writes carrying StatusCode/timestamps
            # (BadWriteNotSupported), so send a value-only DataValue.
            self._node(key).write_value(ua.DataValue(variant, StatusCode=None))

    def _pose_array_variant(self, key: str, poses: Sequence[tuple[int, int]]) -> Any:
        """Encode (X, Y) pairs as an array of the PLC's Pose struct.

        The PLC exposes VisionResult.Pose only as a whole array (no per-element
        nodes), so the struct is encoded by hand: X Int16, Y Int16, little-endian.
        """
        from asyncua import ua

        if key not in self._encoding_ids:
            # Look up the struct's "Default Binary" encoding id at runtime: the
            # numeric id is assigned by the PLC build and may change.
            data_type = self._client.get_node(self._node(key).read_data_type())
            for ref in data_type.get_references(refs=ua.ObjectIds.HasEncoding):
                if ref.BrowseName.Name == "Default Binary":
                    self._encoding_ids[key] = ua.NodeId(
                        ref.NodeId.Identifier, ref.NodeId.NamespaceIndex
                    )
                    break
            else:
                raise RuntimeError(f"{key}: struct has no Default Binary encoding")
        type_id = self._encoding_ids[key]
        items = [
            ua.ExtensionObject(TypeId=type_id, Body=_POSE_STRUCT.pack(x, y)) for x, y in poses
        ]
        return ua.Variant(items, ua.VariantType.ExtensionObject)

    def _node(self, key: str) -> Any:
        if self._client is None:
            raise RuntimeError("OPC UA client is not connected")
        normalized = key.lower()
        if normalized not in self._nodes:
            self._nodes[normalized] = self._client.get_node(self.config.node(normalized).node_id)
        return self._nodes[normalized]


def to_plc_int(value_mm: float, unit_mm: float) -> int:
    """mm -> PLC INT count of unit_mm (unit 0.001: 0.002 mm -> 2).

    Decimal arithmetic avoids float error (float 1.0005 / 0.001 is 1000.4999...;
    Decimal gives 1000.5, then 1001).
    Rounds half away from zero and rejects values outside the INT range.
    """
    count = Decimal(str(value_mm)) / Decimal(str(unit_mm))
    result = int(count.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if not INT16_MIN <= result <= INT16_MAX:
        raise ValueError(
            f"{value_mm} mm is outside the PLC INT range "
            f"({INT16_MIN}..{INT16_MAX} x {unit_mm} mm)"
        )
    return result


def commit_result(
    client: OpcUaClient,
    *,
    poses_mm: Sequence[tuple[float, float]] = (),
    error_code: int = 0,
    unit_mm: float,
) -> None:
    """Write one VisionResult; Valid=True is written last as the "done" signal.

    Valid means processing finished, not that holes were found: error_code 0
    needs 1..MAX_POSES poses, any other code carries none. poses_mm are (X, Y)
    in millimetres; each is written as an INT count of unit_mm (0.001 mm in
    configs/config.json). Unused pose slots are cleared to 0.
    The PLC clears Valid after reading.
    """
    if error_code == 0 and not 1 <= len(poses_mm) <= MAX_POSES:
        raise ValueError(f"error_code 0 needs 1..{MAX_POSES} poses")
    if error_code != 0 and poses_mm:
        raise ValueError("a failed result must not carry poses")
    slots = [(to_plc_int(x, unit_mm), to_plc_int(y, unit_mm)) for x, y in poses_mm]

    with client.lock:
        _write_result_fields(client, slots, error_code)
        client.write("vision_result_valid", True)


def clear_result(client: OpcUaClient) -> None:
    """Zero every VisionResult point and leave Valid=False."""
    with client.lock:
        _write_result_fields(client, [], 0)


def _write_result_fields(client: OpcUaClient, slots: list[tuple[int, int]], error_code: int) -> None:
    # Withdraw the previous result so the PLC never reads a half-written one.
    client.write("vision_result_valid", False)
    client.write("vision_result_pose", slots + [(0, 0)] * (MAX_POSES - len(slots)))
    client.write("vision_result_pose_count", len(slots))
    client.write("vision_result_error_code", int(error_code))


class Heartbeat:
    """Toggle CCD_Heartbeat between 0 and 1 in a background thread."""

    def __init__(self, client: OpcUaClient, interval_seconds: float = 1.0) -> None:
        if interval_seconds <= 0:
            raise ValueError("heartbeat interval must be greater than zero")
        self._client = client
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="opcua-heartbeat", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self._interval + 1.0)
            self._thread = None

    def _run(self) -> None:
        value = 0
        while not self._stop.is_set():
            if self._client.connected:
                try:
                    self._client.write("ccd_heartbeat", value)
                    value = 1 - value
                except Exception as exc:  # noqa: BLE001 - keep beating after errors
                    LOGGER.warning("failed to write CCD heartbeat %s: %s", value, exc)
            self._stop.wait(self._interval)


def _parse_cli_value(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        return int(value)
    except ValueError:
        return float(value)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Test OPC UA communication with the PLC")
    parser.add_argument("--config", default=str(OPCUA_CONFIG_PATH))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--list", action="store_true", help="list configured nodes")
    action.add_argument("--read", metavar="KEY", help="read one node")
    action.add_argument("--read-all", action="store_true", help="read every node")
    action.add_argument("--write", nargs=2, metavar=("KEY", "VALUE"), help="write one node")
    args = parser.parse_args(argv)

    client = OpcUaClient(args.config)
    if args.list:
        print(json.dumps(
            {key: {"node_id": n.node_id, "data_type": n.data_type}
             for key, n in client.config.nodes.items()},
            ensure_ascii=False, indent=2,
        ))
        return 0

    with client:
        if args.read:
            print(client.read(args.read))
        elif args.read_all:
            for key in client.config.nodes:
                try:
                    print(f"{key} = {client.read(key)}")
                except Exception as exc:  # noqa: BLE001 - report every node
                    print(f"{key} ! {exc}")
        else:
            key, raw = args.write
            client.write(key, _parse_cli_value(raw))
            print(f"{key} <- {client.read(key)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
