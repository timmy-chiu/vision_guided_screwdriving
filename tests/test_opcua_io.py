import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from opcua_io import (
    OPCUA_CONFIG_PATH,
    EquipmentStatus,
    OpcUaClient,
    clear_result,
    commit_result,
    load_opcua_config,
    to_plc_int,
    value_only_datavalue,
)


class FakeClient:
    def __init__(self):
        self.config = load_opcua_config()
        self.lock = threading.RLock()
        self.writes = []

    def write(self, key, value):
        self.config.node(key)  # every key must exist in the point table
        self.writes.append((key, value))


class ConfigTests(unittest.TestCase):
    def test_point_table(self):
        config = load_opcua_config(OPCUA_CONFIG_PATH)
        self.assertTrue(config.connection.endpoint.startswith("opc.tcp://"))
        self.assertEqual(config.node("ccd_trigger").node_id, "ns=6;s=::AsGlobalPV:CCDTrigger")
        self.assertEqual(config.node("vision_result_valid").data_type, "Boolean")
        self.assertEqual(
            config.node("vision_result_pose").node_id,
            "ns=6;s=::AsGlobalPV:VisionResult.Pose",
        )
        self.assertEqual(config.node("vision_result_pose").data_type, "PoseArray")
        self.assertNotIn("number", config.nodes)
        self.assertNotIn("vision_result_number", config.nodes)
        self.assertEqual(len(config.nodes), 8)

    def test_status_codes_match_plc(self):
        self.assertEqual(EquipmentStatus.STOPPED, 0)
        self.assertEqual(EquipmentStatus.RUNNING, 1)
        self.assertEqual(EquipmentStatus.HOMING, 2)
        self.assertEqual(EquipmentStatus.ERROR, 3)

    def test_keepalive_subscription_config(self):
        sub = load_opcua_config(OPCUA_CONFIG_PATH).keepalive_subscription
        self.assertTrue(sub.enabled)
        self.assertEqual(sub.node, "ccd_trigger")
        self.assertEqual(sub.sampling_interval_ms, 50)
        self.assertEqual(sub.publishing_interval_ms, 100)
        self.assertEqual(sub.keepalive_count, 50)


def _write_config(directory: str, **sections) -> Path:
    data = json.loads(OPCUA_CONFIG_PATH.read_text(encoding="utf-8"))
    data.pop("keepalive_subscription", None)
    data.update(sections)
    path = Path(directory) / "opcua_nodes.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class SubscriptionConfigTests(unittest.TestCase):
    def test_missing_section_defaults_to_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = load_opcua_config(_write_config(tmp)).keepalive_subscription
        self.assertTrue(sub.enabled)
        self.assertEqual((sub.node, sub.sampling_interval_ms, sub.publishing_interval_ms,
                          sub.keepalive_count), ("ccd_trigger", 50, 100, 50))

    def test_rejects_bad_values(self):
        bad = [
            {"node": "no_such_node"},
            {"sampling_interval_ms": 0},
            {"publishing_interval_ms": -1},
            {"keepalive_count": 0},
        ]
        for raw in bad:
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(RuntimeError):
                    load_opcua_config(_write_config(tmp, keepalive_subscription=raw))

    def test_disabled_skips_validation(self):
        raw = {"enabled": False, "node": "no_such_node"}
        with tempfile.TemporaryDirectory() as tmp:
            sub = load_opcua_config(_write_config(tmp, keepalive_subscription=raw)).keepalive_subscription
        self.assertFalse(sub.enabled)


class FakeSubscription:
    def __init__(self, owner):
        self.owner = owner

    def subscribe_data_change(self, node, sampling_interval=0.0):
        self.owner.monitored.append((node, sampling_interval))
        return 1


class FakeSyncClient:
    """Stands in for asyncua.sync.Client during connect()."""

    instances = []
    fail_subscription = False

    def __init__(self, url, timeout=4, watchdog_intervall=1.0):
        self.aio_obj = mock.Mock(session_timeout=3_600_000, secure_channel_timeout=3_600_000)
        self.subscriptions = []
        self.monitored = []
        FakeSyncClient.instances.append(self)

    def set_user(self, username):
        pass

    def set_password(self, password):
        pass

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_node(self, node_id):
        return node_id

    def create_subscription(self, params, handler):
        if FakeSyncClient.fail_subscription:
            raise TimeoutError("no answer")
        self.subscriptions.append((params, handler))
        return FakeSubscription(self)


class KeepaliveSubscriptionTests(unittest.TestCase):
    def setUp(self):
        FakeSyncClient.instances = []
        FakeSyncClient.fail_subscription = False
        patcher = mock.patch("asyncua.sync.Client", FakeSyncClient)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_connect_opens_subscription_on_trigger(self):
        client = OpcUaClient(load_opcua_config())
        client.connect()
        fake = FakeSyncClient.instances[-1]
        self.assertEqual(len(fake.subscriptions), 1)
        params, handler = fake.subscriptions[0]
        self.assertEqual(params.RequestedPublishingInterval, 100)
        self.assertEqual(params.RequestedMaxKeepAliveCount, 50)
        self.assertGreaterEqual(params.RequestedLifetimeCount, 3 * params.RequestedMaxKeepAliveCount)
        self.assertTrue(params.PublishingEnabled)
        self.assertEqual(fake.monitored, [("ns=6;s=::AsGlobalPV:CCDTrigger", 50)])
        handler.datachange_notification(None, 1, None)  # notifications are ignored

    def test_each_reconnect_opens_a_new_subscription(self):
        client = OpcUaClient(load_opcua_config())
        client.connect()
        client.disconnect()
        client.connect()
        self.assertEqual([len(f.subscriptions) for f in FakeSyncClient.instances], [1, 1])

    def test_disabled_opens_none(self):
        config = load_opcua_config()
        config = replace(config, keepalive_subscription=replace(
            config.keepalive_subscription, enabled=False))
        client = OpcUaClient(config)
        client.connect()
        self.assertEqual(FakeSyncClient.instances[-1].subscriptions, [])

    def test_failure_is_logged_and_connection_kept(self):
        FakeSyncClient.fail_subscription = True
        client = OpcUaClient(load_opcua_config())
        with self.assertLogs("opcua_io", level="WARNING") as logs:
            client.connect()
        self.assertTrue(client.connected)
        self.assertIn("keep-alive subscription on ccd_trigger failed", "\n".join(logs.output))


class PlcUnitTests(unittest.TestCase):
    def test_thousandths_of_mm(self):
        cases = {
            0.002: 2,
            0.0025: 3,  # half away from zero
            -0.0025: -3,
            1.0005: 1001,  # float 1.0005 / 0.001 = 1000.4999..., Decimal gives 1000.5
            0.0024: 2,
            12.3456: 12346,
            32.767: 32767,
            -32.768: -32768,
        }
        for mm, expected in cases.items():
            with self.subTest(mm=mm):
                self.assertEqual(to_plc_int(mm, 0.001), expected)

    def test_other_unit(self):
        self.assertEqual(to_plc_int(10.5, 1), 11)
        self.assertEqual(to_plc_int(0.02, 0.01), 2)
        self.assertEqual(to_plc_int(0.285, 0.01), 29)  # float gives 28.4999...

    def test_out_of_int_range(self):
        for mm in (32.768, -32.769, 400.0):
            with self.subTest(mm=mm), self.assertRaises(ValueError):
                to_plc_int(mm, 0.001)


class CommitTests(unittest.TestCase):
    def test_valid_result_order_and_values(self):
        client = FakeClient()
        commit_result(client, poses_mm=[(10.5, -3.5055)], unit_mm=0.001)
        self.assertEqual(client.writes[0], ("vision_result_valid", False))
        self.assertEqual(client.writes[-1], ("vision_result_valid", True))
        values = dict(client.writes[:-1])
        self.assertEqual(values["vision_result_pose"], [(10500, -3506), (0, 0)])
        self.assertEqual(values["vision_result_pose_count"], 1)
        self.assertEqual(values["vision_result_error_code"], 0)

    def test_failed_result_still_sets_valid_done(self):
        client = FakeClient()
        commit_result(client, error_code=2, unit_mm=0.001)
        values = dict(client.writes[:-1])
        self.assertEqual(values["vision_result_pose_count"], 0)
        self.assertEqual(values["vision_result_error_code"], 2)
        self.assertEqual(client.writes[-1], ("vision_result_valid", True))

    def test_clear_result_leaves_valid_false(self):
        client = FakeClient()
        clear_result(client)
        self.assertNotIn(("vision_result_valid", True), client.writes)
        self.assertEqual(dict(client.writes)["vision_result_valid"], False)
        self.assertEqual(dict(client.writes)["vision_result_pose_count"], 0)

    def test_rejects_bad_input(self):
        client = FakeClient()
        with self.assertRaises(ValueError):
            commit_result(client, unit_mm=0.001)  # error_code 0 with no poses
        with self.assertRaises(ValueError):
            commit_result(client, poses_mm=[(0, 0)] * 3, unit_mm=0.001)
        with self.assertRaises(ValueError):
            commit_result(client, poses_mm=[(0, 0)], error_code=1, unit_mm=0.001)
        with self.assertRaises(ValueError):
            commit_result(client, poses_mm=[(32.768, 0)], unit_mm=0.001)  # > 32.767 mm
        self.assertEqual(client.writes, [])


class ValueOnlyDataValueTests(unittest.TestCase):
    def test_write_carries_value_only(self):
        # B&R answers BadWriteNotSupported to a write carrying a StatusCode or
        # timestamps; the encoding mask must say "value only" (0x01) on every
        # asyncua version (the status field is StatusCode_ in 1.x, StatusCode in 2.x).
        from asyncua import ua
        from asyncua.ua.ua_binary import struct_to_binary

        data_value = value_only_datavalue(ua.Variant(2, ua.VariantType.Int16))
        self.assertIsNone(data_value.StatusCode)
        self.assertEqual(struct_to_binary(data_value)[0], 0x01)


if __name__ == "__main__":
    unittest.main()
