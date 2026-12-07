import threading
import unittest

from opcua_io import (
    OPCUA_CONFIG_PATH,
    EquipmentStatus,
    clear_result,
    commit_result,
    load_opcua_config,
    to_plc_int,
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
            config.node("vision_result_pose_1_y").node_id,
            "ns=6;s=::AsGlobalPV:VisionResult.Pose[1].Y",
        )
        self.assertNotIn("number", config.nodes)
        self.assertNotIn("vision_result_number", config.nodes)
        self.assertEqual(len(config.nodes), 11)

    def test_status_codes_match_plc(self):
        self.assertEqual(EquipmentStatus.STOPPED, 0)
        self.assertEqual(EquipmentStatus.RUNNING, 1)
        self.assertEqual(EquipmentStatus.HOMING, 2)
        self.assertEqual(EquipmentStatus.ERROR, 3)


class CommitTests(unittest.TestCase):
    def test_valid_result_order_and_values(self):
        client = FakeClient()
        commit_result(client, poses_mm=[(10.5, -3.5)])
        self.assertEqual(client.writes[0], ("vision_result_valid", False))
        self.assertEqual(client.writes[-1], ("vision_result_valid", True))
        values = dict(client.writes[:-1])
        self.assertEqual(values["vision_result_pose_0_x"], 11)
        self.assertEqual(values["vision_result_pose_0_y"], -4)
        self.assertEqual(values["vision_result_pose_1_x"], 0)
        self.assertEqual(values["vision_result_pose_count"], 1)
        self.assertEqual(values["vision_result_error_code"], 0)

    def test_failed_result_still_sets_valid_done(self):
        client = FakeClient()
        commit_result(client, error_code=2)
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
            commit_result(client)  # error_code 0 with no poses
        with self.assertRaises(ValueError):
            commit_result(client, poses_mm=[(0, 0)] * 3)
        with self.assertRaises(ValueError):
            commit_result(client, poses_mm=[(0, 0)], error_code=1)
        with self.assertRaises(ValueError):
            to_plc_int(40000)
        self.assertEqual(client.writes, [])


if __name__ == "__main__":
    unittest.main()
