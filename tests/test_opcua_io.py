import threading
import unittest

from opcua_io import (
    OPCUA_CONFIG_PATH,
    EquipmentStatus,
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
