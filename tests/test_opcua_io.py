import threading
import unittest

from opcua_io import OPCUA_CONFIG_PATH, commit_result, load_opcua_config, to_plc_int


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
        self.assertEqual(config.connection.endpoint, "opc.tcp://192.168.1.30:4880")
        self.assertEqual(config.node("Number").node_id, "ns=6;s=::AsGlobalPV:Number")
        self.assertEqual(config.node("vision_result_valid").data_type, "Boolean")
        self.assertEqual(
            config.node("vision_result_pose_1_y").node_id,
            "ns=6;s=::AsGlobalPV:VisionResult.Pose[1].Y",
        )
        self.assertEqual(len(config.nodes), 12)


class CommitTests(unittest.TestCase):
    def test_valid_result_order_and_values(self):
        client = FakeClient()
        commit_result(client, number=7, valid=True, poses_mm=[(10.5, -3.5)])
        self.assertEqual(client.writes[0], ("vision_result_valid", False))
        self.assertEqual(client.writes[-2], ("vision_result_valid", True))
        self.assertEqual(client.writes[-1], ("vision_result_number", 7))
        values = dict(client.writes)
        self.assertEqual(values["vision_result_pose_0_x"], 11)
        self.assertEqual(values["vision_result_pose_0_y"], -4)
        self.assertEqual(values["vision_result_pose_1_x"], 0)
        self.assertEqual(values["vision_result_pose_count"], 1)

    def test_invalid_result_clears_poses(self):
        client = FakeClient()
        commit_result(client, number=3, valid=False, error_code=2)
        values = dict(client.writes)
        self.assertEqual(values["vision_result_pose_count"], 0)
        self.assertEqual(values["vision_result_error_code"], 2)
        self.assertFalse(values["vision_result_valid"])
        self.assertEqual(client.writes[-1], ("vision_result_number", 3))

    def test_rejects_bad_input(self):
        client = FakeClient()
        with self.assertRaises(ValueError):
            commit_result(client, number=1, valid=True)
        with self.assertRaises(ValueError):
            commit_result(client, number=1, valid=True, poses_mm=[(0, 0)] * 3)
        with self.assertRaises(ValueError):
            to_plc_int(40000)
        self.assertEqual(client.writes, [])


if __name__ == "__main__":
    unittest.main()
