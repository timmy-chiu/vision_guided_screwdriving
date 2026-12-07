import json
import tempfile
import threading
import unittest
from pathlib import Path

from flow_test_runner import FixedPoseProvider, load_test_config
from opcua_io import EquipmentStatus, load_opcua_config
from vision_cycle import ErrorCode, HardwareFailure, VisionCycle, VisionFailure


class FakePlc:
    """Stands in for OpcUaClient: a dict of node values plus a write log."""

    def __init__(self, status=EquipmentStatus.STARTED, number=1):
        self.config = load_opcua_config()
        self.lock = threading.RLock()
        self.connected = True
        self.values = {"equipment_status": int(status), "number": number}
        self.writes = []
        self.fail_next_writes = 0

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def read(self, key):
        return self.values[self.config.node(key) and key]

    def write(self, key, value):
        self.config.node(key)
        if self.fail_next_writes:
            self.fail_next_writes -= 1
            raise ConnectionError("simulated OPC UA failure")
        self.values[key] = value
        self.writes.append((key, value))


class StubProvider:
    def __init__(self, *outcomes):
        self.outcomes = list(outcomes)
        self.prepared = False

    def prepare(self):
        self.prepared = True

    def locate(self, number):
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_cycle(plc, *outcomes):
    cycle = VisionCycle(plc, StubProvider(*outcomes))
    cycle.poll_once()  # first read only records the PLC Number
    return cycle


class VisionCycleTests(unittest.TestCase):
    def test_first_read_and_unchanged_number_do_not_trigger(self):
        plc = FakePlc()
        cycle = make_cycle(plc)
        self.assertIsNone(cycle.poll_once())
        self.assertEqual(plc.writes, [])

    def test_two_holes(self):
        plc = FakePlc()
        cycle = make_cycle(plc, [(100.4, 50.5), (200.0, -50.5)])
        plc.values["number"] = 2
        result = cycle.poll_once()
        self.assertTrue(result.valid)
        v = plc.values
        self.assertEqual(v["vision_result_pose_count"], 2)
        self.assertEqual((v["vision_result_pose_0_x"], v["vision_result_pose_0_y"]), (100, 51))
        self.assertEqual((v["vision_result_pose_1_x"], v["vision_result_pose_1_y"]), (200, -51))
        self.assertEqual(v["vision_result_error_code"], 0)
        self.assertTrue(v["vision_result_valid"])
        self.assertEqual(plc.writes[-1], ("vision_result_number", 2))

    def test_one_hole_clears_second_pose(self):
        plc = FakePlc()
        plc.values.update(vision_result_pose_1_x=99, vision_result_pose_1_y=99)
        cycle = make_cycle(plc, [(10.0, 20.0)])
        plc.values["number"] = 2
        cycle.poll_once()
        v = plc.values
        self.assertEqual(v["vision_result_pose_count"], 1)
        self.assertEqual((v["vision_result_pose_0_x"], v["vision_result_pose_0_y"]), (10, 20))
        self.assertEqual((v["vision_result_pose_1_x"], v["vision_result_pose_1_y"]), (0, 0))

    def test_ignored_unless_plc_started(self):
        for status in (EquipmentStatus.HOMING, EquipmentStatus.STOPPED, EquipmentStatus.ERROR):
            with self.subTest(status=status.name):
                plc = FakePlc(status=status)
                cycle = make_cycle(plc, [(1.0, 1.0)])
                plc.values["number"] = 2
                self.assertIsNone(cycle.poll_once())
                self.assertEqual(plc.writes, [])

    def test_number_wraps_around(self):
        plc = FakePlc(number=32767)
        cycle = make_cycle(plc, [(1.0, 1.0)])
        plc.values["number"] = 1
        self.assertTrue(cycle.poll_once().valid)
        self.assertEqual(plc.values["vision_result_number"], 1)

    def test_not_found(self):
        plc = FakePlc()
        cycle = make_cycle(plc, VisionFailure("no holes"))
        plc.values["number"] = 2
        cycle.poll_once()
        v = plc.values
        self.assertFalse(v["vision_result_valid"])
        self.assertEqual(v["vision_result_pose_count"], 0)
        self.assertEqual(v["vision_result_error_code"], ErrorCode.NOT_FOUND)
        self.assertEqual(v["vision_result_number"], 2)

    def test_bad_provider_output_is_internal_error(self):
        for outcome in ([], [(0, 0)] * 3, [(40000.0, 0.0)], RuntimeError("boom")):
            with self.subTest(outcome=outcome):
                plc = FakePlc()
                cycle = make_cycle(plc, outcome)
                plc.values["number"] = 2
                with self.assertLogs("vision_cycle", "WARNING"):
                    cycle.poll_once()
                self.assertFalse(plc.values["vision_result_valid"])
                self.assertEqual(plc.values["vision_result_error_code"], ErrorCode.INTERNAL)

    def test_hardware_failure_sets_ccd_error_then_recovers(self):
        plc = FakePlc()
        cycle = make_cycle(plc, HardwareFailure("camera lost"), [(1.0, 2.0)])
        plc.values["number"] = 2
        cycle.poll_once()
        self.assertEqual(plc.values["ccd_equipment_status"], EquipmentStatus.ERROR)
        self.assertEqual(plc.values["vision_result_error_code"], ErrorCode.HARDWARE)
        plc.values["number"] = 3
        cycle.poll_once()
        self.assertEqual(plc.values["ccd_equipment_status"], EquipmentStatus.STARTED)
        self.assertTrue(plc.values["vision_result_valid"])

    def test_failed_commit_is_retried(self):
        plc = FakePlc()
        cycle = make_cycle(plc, [(5.0, 6.0)])
        cycle.ccd_status = EquipmentStatus.STARTED
        plc.values["number"] = 2
        plc.fail_next_writes = 1
        with self.assertRaises(ConnectionError):
            cycle.poll_once()
        self.assertIsNotNone(cycle.pending)
        self.assertIsNone(cycle.poll_once())  # pending result written, no new trigger
        self.assertIsNone(cycle.pending)
        self.assertEqual(plc.values["vision_result_number"], 2)
        self.assertEqual(plc.values["vision_result_pose_0_x"], 5)

    def test_startup_reports_homing_then_started(self):
        plc = FakePlc()
        plc.connected = False
        cycle = VisionCycle(plc, StubProvider())
        cycle._ensure_ready()
        statuses = [v for k, v in plc.writes if k == "ccd_equipment_status"]
        self.assertEqual(statuses, [EquipmentStatus.HOMING, EquipmentStatus.STARTED])
        self.assertTrue(cycle.provider.prepared)

    def test_startup_clears_vision_result_and_number(self):
        plc = FakePlc(number=15)
        plc.connected = False
        plc.values.update(
            vision_result_valid=True, vision_result_number=14, vision_result_pose_count=2,
            vision_result_pose_0_x=100, vision_result_pose_1_y=50, vision_result_error_code=1,
        )
        cycle = VisionCycle(plc, StubProvider([(1.0, 2.0)]))
        cycle._ensure_ready()
        vision_keys = [k for k in plc.config.nodes if k.startswith("vision_result_")]
        for key in vision_keys + ["number"]:
            self.assertEqual(plc.values[key], 0, key)
        self.assertIs(plc.values["vision_result_valid"], False)
        self.assertEqual(cycle.last_number, 0)

        self.assertIsNone(cycle.poll_once())  # still 0: no trigger
        plc.values["number"] = 1              # PLC's first count triggers at once
        self.assertTrue(cycle.poll_once().valid)
        self.assertEqual(plc.values["vision_result_number"], 1)

    def test_clear_only_once(self):
        plc = FakePlc()
        cycle = VisionCycle(plc, StubProvider())
        cycle._ensure_ready()
        plc.disconnect()
        plc.values["number"] = 9
        cycle._ensure_ready()  # reconnect must not wipe a live Number
        self.assertEqual(plc.values["number"], 9)

    def test_run_reports_stopped_on_exit(self):
        plc = FakePlc()
        stop = threading.Event()
        stop.set()
        VisionCycle(plc, StubProvider()).run(stop)
        self.assertEqual(plc.writes[-1], ("ccd_equipment_status", EquipmentStatus.STOPPED))
        self.assertFalse(plc.connected)


class FlowTestConfigTests(unittest.TestCase):
    def write_config(self, data):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "test_config.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_default_config(self):
        config = load_test_config()
        self.assertTrue(config.opcua_config.is_file())
        self.assertIn(config.pose_count, (0, 1, 2))

    def test_pose_count_selects_poses(self):
        poses = [{"x": 1, "y": 2}, {"x": 3, "y": 4}]
        path = self.write_config({"pose_count": 1, "poses": poses, "process_delay_ms": 0})
        self.assertEqual(FixedPoseProvider(path).locate(1), [(1.0, 2.0)])

    def test_pose_count_zero_simulates_failure(self):
        path = self.write_config({"pose_count": 0, "poses": [], "error_code": 1})
        with self.assertRaises(VisionFailure) as ctx:
            FixedPoseProvider(path).locate(1)
        self.assertEqual(ctx.exception.error_code, 1)

    def test_invalid_config(self):
        for data in (
            {"pose_count": 3, "poses": [{"x": 0, "y": 0}] * 3},
            {"pose_count": 2, "poses": [{"x": 0, "y": 0}]},
            {"pose_count": 0, "poses": [], "error_code": 0},
        ):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    load_test_config(self.write_config(data))
                with self.assertRaises(VisionFailure) as ctx:
                    FixedPoseProvider(self.write_config(data)).locate(1)
                self.assertEqual(ctx.exception.error_code, ErrorCode.INTERNAL)


if __name__ == "__main__":
    unittest.main()
