"""OPC UA communication with the PLC (Vision::VisionIO points).

PLC -> PC: Equipment_status, CCDTrigger (PLC sets 1 to take a photo; PC clears to 0).
PC -> PLC: CCD_Equipment_status, CCD_Heartbeat, VisionResult
           (PC sets Valid=True when done; PLC clears it after reading).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import struct
import threading
import time
from dataclasses import dataclass, field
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
# A read/write slower than this is logged: it shows PLC latency building up
# before a timeout, which the timeout alone does not.
SLOW_REQUEST_MS = 500.0
# How often a latency summary is logged while connected.
LATENCY_REPORT_INTERVAL_S = 600.0


@dataclass(frozen=True)
class OpcUaConnectionConfig:
    endpoint: str
    username: str = ""
    password: str = ""
    timeout_seconds: float = 4.0
    # asyncua probes the server every watchdog interval and gives the probe the
    # same time to answer; a late answer marks the client disconnected.
    watchdog_interval_seconds: float = 4.0


@dataclass(frozen=True)
class OpcUaSubscriptionConfig:
    """A subscription kept open only so the PLC answers Read/Write promptly.

    With no subscription on it, the PLC's OPC UA server held back roughly one
    Read/Write response in ten for up to about 1 s; with one subscription open
    that dropped by about 85% (2026-12-11: about 40 per minute over 500 ms
    without, about 6 with). CCDTrigger is still polled; notifications are ignored.
    """

    enabled: bool = True
    node: str = "ccd_trigger"
    sampling_interval_ms: float = 50.0
    publishing_interval_ms: float = 100.0
    # The server sends an empty publish response after this many publishing
    # intervals without a change (50 x 100 ms: every 5 s). asyncua recreates a
    # subscription that sends nothing for 1.5 keep-alive periods, and recreates
    # it by reconnecting if that fails; the PLC holds responses for up to about
    # 2.5 s, so a 1 s keep-alive (count 10) was recreated three times in 10 min.
    keepalive_count: int = 50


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
    keepalive_subscription: OpcUaSubscriptionConfig = field(
        default_factory=OpcUaSubscriptionConfig
    )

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
    timeout_seconds = float(connection.get("timeout_seconds", 4.0))
    keepalive_subscription = _load_subscription_config(
        data.get("keepalive_subscription", {}), nodes
    )
    return OpcUaConfig(
        connection=OpcUaConnectionConfig(
            endpoint=endpoint,
            username=str(connection.get("username", "") or ""),
            password=str(connection.get("password", "") or ""),
            timeout_seconds=timeout_seconds,
            watchdog_interval_seconds=float(
                connection.get("watchdog_interval_seconds", timeout_seconds)
            ),
        ),
        polling_interval_ms=int(polling.get("interval_ms", 50)),
        reconnect_interval_ms=int(polling.get("reconnect_interval_ms", 1000)),
        nodes=nodes,
        keepalive_subscription=keepalive_subscription,
    )


def _load_subscription_config(
    raw: dict[str, Any], nodes: dict[str, OpcUaNodeConfig]
) -> OpcUaSubscriptionConfig:
    defaults = OpcUaSubscriptionConfig()
    config = OpcUaSubscriptionConfig(
        enabled=bool(raw.get("enabled", defaults.enabled)),
        node=str(raw.get("node", defaults.node)).strip().lower(),
        sampling_interval_ms=float(raw.get("sampling_interval_ms", defaults.sampling_interval_ms)),
        publishing_interval_ms=float(
            raw.get("publishing_interval_ms", defaults.publishing_interval_ms)
        ),
        keepalive_count=int(raw.get("keepalive_count", defaults.keepalive_count)),
    )
    if config.enabled:
        if config.node not in nodes:
            raise RuntimeError(
                f"keepalive_subscription.node {config.node!r} is not one of the nodes"
            )
        if config.sampling_interval_ms <= 0 or config.publishing_interval_ms <= 0:
            raise RuntimeError("keepalive_subscription intervals must be greater than zero")
        if config.keepalive_count < 1:
            raise RuntimeError("keepalive_subscription.keepalive_count must be at least 1")
    return config


def value_only_datavalue(variant: Any) -> Any:
    """A DataValue carrying only the value: B&R servers reject writes that carry
    a StatusCode or timestamps (BadWriteNotSupported).

    asyncua 1.0-1.1 name the status field StatusCode_ (StatusCode is a read-only
    property there); 2.x name it StatusCode.
    """
    from asyncua import ua

    names = {f.name for f in dataclasses.fields(ua.DataValue)}
    status_field = "StatusCode_" if "StatusCode_" in names else "StatusCode"
    return ua.DataValue(variant, **{status_field: None})


class _LatencyStats:
    """Request latency since the last report, for the periodic summary log."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.since = time.monotonic()
        self.count = 0
        self.total_ms = 0.0
        self.max_ms = 0.0
        self.slow = 0

    def add(self, elapsed_ms: float) -> None:
        self.count += 1
        self.total_ms += elapsed_ms
        self.max_ms = max(self.max_ms, elapsed_ms)
        if elapsed_ms >= SLOW_REQUEST_MS:
            self.slow += 1

    def summary(self) -> str:
        avg = self.total_ms / self.count if self.count else 0.0
        return (
            f"{self.count} requests in {time.monotonic() - self.since:.0f} s, "
            f"avg {avg:.1f} ms, max {self.max_ms:.0f} ms, "
            f"slow(>={SLOW_REQUEST_MS:.0f} ms) {self.slow}"
        )


class _IgnoreNotifications:
    """Handler for the keep-alive subscription, whose data is not used.

    asyncua needs a handler: without one it queues every notification for an
    iterator that nothing here would read.
    """

    def datachange_notification(self, node: Any, val: Any, data: Any) -> None:
        pass

    def status_change_notification(self, status: Any) -> None:
        LOGGER.warning("keep-alive subscription status changed: %s", status)


class OpcUaClient:
    """Thin, thread-safe wrapper around asyncua (sync API) using config node keys."""

    def __init__(self, config: OpcUaConfig | str | Path = OPCUA_CONFIG_PATH) -> None:
        self.config = load_opcua_config(config) if isinstance(config, (str, Path)) else config
        self._client: Any = None
        self._nodes: dict[str, Any] = {}
        self._encoding_ids: dict[str, Any] = {}
        self.lock = threading.RLock()
        self._connected_at = 0.0
        self._latency = _LatencyStats()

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
            # asyncua's default watchdog (1 s probe, 1 s timeout) treats one slow
            # PLC answer as a lost connection: the 2026-12-10 flow test dropped
            # every few minutes with "Future for request id N is already done",
            # i.e. the PLC did answer, just after more than 1 s.
            client = Client(
                conn.endpoint,
                timeout=conn.timeout_seconds,
                watchdog_intervall=conn.watchdog_interval_seconds,
            )
            client.aio_obj.connection_lost_callback = self._on_connection_lost
            if conn.username:
                client.set_user(conn.username)
            if conn.password:
                client.set_password(conn.password)
            started = time.perf_counter()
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
            self._connected_at = time.monotonic()
            self._latency.reset()
            LOGGER.info(
                "session up in %.0f ms (request timeout %.1f s, watchdog %.1f s, "
                "session timeout %.0f s, channel lifetime %.0f s as revised by the server)",
                (time.perf_counter() - started) * 1000,
                conn.timeout_seconds,
                conn.watchdog_interval_seconds,
                client.aio_obj.session_timeout / 1000,
                client.aio_obj.secure_channel_timeout / 1000,
            )
            self._start_keepalive_subscription(client)

    def _start_keepalive_subscription(self, client: Any) -> None:
        """Open the subscription that keeps the PLC answering promptly.

        Polling works without it, only slower, so a failure is logged, not raised.
        """
        from asyncua import ua

        sub = self.config.keepalive_subscription
        if not sub.enabled:
            return
        params = ua.CreateSubscriptionParameters(
            RequestedPublishingInterval=sub.publishing_interval_ms,
            # The server deletes the subscription after this many publishing
            # intervals with no publish request (at least 3 keep-alive periods),
            # so one left by a lost connection is gone in 6 keep-alive periods.
            RequestedLifetimeCount=sub.keepalive_count * 6,
            RequestedMaxKeepAliveCount=sub.keepalive_count,
            MaxNotificationsPerPublish=0,
            PublishingEnabled=True,
            Priority=0,
        )
        try:
            subscription = client.create_subscription(params, _IgnoreNotifications())
            subscription.subscribe_data_change(
                client.get_node(self.config.node(sub.node).node_id),
                sampling_interval=sub.sampling_interval_ms,
            )
        except Exception as exc:  # noqa: BLE001 - polling still works without it
            LOGGER.warning(
                "keep-alive subscription on %s failed, PLC responses may be slow: %s: %s",
                sub.node, type(exc).__name__, exc,
            )
            return
        LOGGER.info(
            "keep-alive subscription on %s (sampling %.0f ms, publishing %.0f ms, keep-alive x%d)",
            sub.node, sub.sampling_interval_ms, sub.publishing_interval_ms, sub.keepalive_count,
        )

    async def _on_connection_lost(self, exc: Exception) -> None:
        """asyncua watchdog gave up on the connection (runs in its event-loop thread)."""
        LOGGER.warning(
            "asyncua watchdog lost the connection after %.1f s: %s: %s",
            time.monotonic() - self._connected_at, type(exc).__name__, exc,
        )

    def disconnect(self) -> None:
        with self.lock:
            client, self._client = self._client, None
            self._nodes.clear()
            if client is not None:
                LOGGER.info(
                    "disconnecting after %.1f s connected; latency since last report: %s",
                    time.monotonic() - self._connected_at, self._latency.summary(),
                )
                client.disconnect()

    def __enter__(self) -> "OpcUaClient":
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.disconnect()

    def read(self, key: str) -> Any:
        with self.lock:
            value = self._timed("read", key, lambda: self._node(key).read_value())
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
            data_value = value_only_datavalue(variant)
            self._timed("write", key, lambda: self._node(key).write_value(data_value))

    def _timed(self, op: str, key: str, request: Any) -> Any:
        """Run one PLC request (caller holds self.lock), logging slow or failed ones."""
        started = time.perf_counter()
        try:
            result = request()
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000
            # ConnectionError here only says the client is already marked
            # disconnected; the reason was logged when that happened.
            if not isinstance(exc, ConnectionError):
                LOGGER.warning(
                    "%s %s failed after %.0f ms: %s: %s",
                    op, key, elapsed_ms, type(exc).__name__, exc,
                )
            self._record(elapsed_ms)
            raise
        elapsed_ms = (time.perf_counter() - started) * 1000
        if elapsed_ms >= SLOW_REQUEST_MS:
            LOGGER.warning("slow %s %s: %.0f ms", op, key, elapsed_ms)
        self._record(elapsed_ms)
        return result

    def _record(self, elapsed_ms: float) -> None:
        self._latency.add(elapsed_ms)
        if time.monotonic() - self._latency.since >= LATENCY_REPORT_INTERVAL_S:
            LOGGER.info("OPC UA latency: %s", self._latency.summary())
            self._latency.reset()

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
