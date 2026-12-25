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

    def __init__(self, status=EquipmentStatus.RUNNING, trigger=0):
        self.config = load_opcua_config()
        self.lock = threading.RLock()
        self.connected = True
        self.values = {"equipment_status": int(status), "ccd_trigger": trigger}
        self.writes = []
        self.fail_on_key = None  # next write to this key raises once

    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def read(self, key):
        self.config.node(key)
        return self.values[key]

    def write(self, key, value):
        self.config.node(key)
        if key == self.fail_on_key:
            self.fail_on_key = None
            raise ConnectionError("simulated OPC UA failure")
        self.values[key] = value
        self.writes.append((key, value))


class StubProvider:
    """locate() returns (or raises) the given outcomes in order."""

    def __init__(self, *outcomes, capture_error=None, on_locate=None):
        self.outcomes = list(outcomes)
        self.capture_error = capture_error  # raised by the next capture() only
        self.on_locate = on_locate
        self.prepared = False
        self.captures = 0

    def prepare(self):
        self.prepared = True

    def capture(self):
        self.captures += 1
        error, self.capture_error = self.capture_error, None
        if error is not None:
            raise error
        return f"frame{self.captures}"

    def locate(self, frame):
        if self.on_locate:
            self.on_locate(frame)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class VisionCycleTests(unittest.TestCase):
    def test_no_trigger_does_nothing(self):
        plc = FakePlc(trigger=0)
        cycle = VisionCycle(plc, StubProvider())
        self.assertIsNone(cycle.poll_once())
        self.assertEqual(plc.writes, [])

    def test_two_holes(self):
        plc = FakePlc(trigger=1)
        cycle = VisionCycle(plc, StubProvider([(10.0004, 5.0005), (20.0, -5.0005)]))
        result = cycle.poll_once()
        self.assertTrue(result.ok)
        v = plc.values
        self.assertEqual(v["ccd_trigger"], 0)
        self.assertEqual(v["vision_result_pose_count"], 2)
        self.assertEqual(v["vision_result_pose"], [(10000, 5001), (20000, -5001)])  # 0.001 mm
        self.assertEqual(v["vision_result_error_code"], 0)
        self.assertEqual(plc.writes[-1], ("vision_result_valid", True))
        self.assertIsNone(cycle.poll_once())  # trigger is 0 now: no second shot

    def test_trigger_cleared_after_capture_before_locate(self):
        plc = FakePlc(trigger=1)
        seen = []
        provider = StubProvider(
            [(1.0, 2.0)], on_locate=lambda frame: seen.append(plc.values["ccd_trigger"])
        )
        VisionCycle(plc, provider).poll_once()
        self.assertEqual(provider.captures, 1)
        self.assertEqual(seen, [0])
        self.assertEqual(plc.writes[0], ("ccd_trigger", 0))

    def test_one_hole_clears_second_pose(self):
        plc = FakePlc(trigger=1)
        plc.values.update(vision_result_pose=[(99, 99), (99, 99)])
        VisionCycle(plc, StubProvider([(10.0, 20.0)])).poll_once()
        v = plc.values
        self.assertEqual(v["vision_result_pose_count"], 1)
        self.assertEqual(v["vision_result_pose"], [(10000, 20000), (0, 0)])

    def test_unit_from_config(self):
        plc = FakePlc(trigger=1)
        VisionCycle(plc, StubProvider([(10.4, 20.5)]), unit_mm=1).poll_once()
        self.assertEqual(plc.values["vision_result_pose"], [(10, 21), (0, 0)])

    def test_trigger_waits_until_plc_running(self):
        for status in (EquipmentStatus.HOMING, EquipmentStatus.STOPPED, EquipmentStatus.ERROR):
            with self.subTest(status=status.name):
                plc = FakePlc(status=status, trigger=1)
                provider = StubProvider([(1.0, 1.0)])
                cycle = VisionCycle(plc, provider)
                self.assertIsNone(cycle.poll_once())
                self.assertEqual(plc.writes, [])
                self.assertEqual(provider.captures, 0)
                self.assertEqual(plc.values["ccd_trigger"], 1)
                plc.values["equipment_status"] = int(EquipmentStatus.RUNNING)
                self.assertTrue(cycle.poll_once().ok)

    def test_status_ignored_when_not_waiting_for_running(self):
        for status in EquipmentStatus:
            with self.subTest(status=status.name):
                plc = FakePlc(status=status, trigger=1)
                cycle = VisionCycle(plc, StubProvider([(1.0, 1.0)]), wait_for_running=False)
                self.assertTrue(cycle.poll_once().ok)
                self.assertEqual(plc.values["ccd_trigger"], 0)
                self.assertTrue(plc.values["vision_result_valid"])
                self.assertIsNone(cycle.poll_once())  # still one shot per trigger

    def test_not_found_still_reports_done(self):
        plc = FakePlc(trigger=1)
        VisionCycle(plc, StubProvider(VisionFailure("no holes"))).poll_once()
        v = plc.values
        self.assertTrue(v["vision_result_valid"])
        self.assertEqual(v["vision_result_pose_count"], 0)
        self.assertEqual(v["vision_result_error_code"], ErrorCode.NOT_FOUND)
        self.assertEqual(v["ccd_trigger"], 0)

    def test_bad_provider_output_is_internal_error(self):
        for outcome in ([], [(0, 0)] * 3, [(32.768, 0.0)], RuntimeError("boom")):
            with self.subTest(outcome=outcome):
                plc = FakePlc(trigger=1)
                cycle = VisionCycle(plc, StubProvider(outcome))
                with self.assertLogs("vision_cycle", "WARNING"):
                    cycle.poll_once()
                self.assertTrue(plc.values["vision_result_valid"])
                self.assertEqual(plc.values["vision_result_error_code"], ErrorCode.INTERNAL)

    def test_capture_hardware_failure_sets_ccd_error_then_recovers(self):
        plc = FakePlc(trigger=1)
        provider = StubProvider([(1.0, 2.0)], capture_error=HardwareFailure("camera lost"))
        cycle = VisionCycle(plc, provider)
        cycle.poll_once()
        self.assertEqual(plc.values["ccd_trigger"], 0)
        self.assertEqual(plc.values["ccd_equipment_status"], EquipmentStatus.ERROR)
        self.assertEqual(plc.values["vision_result_error_code"], ErrorCode.HARDWARE)
        self.assertTrue(plc.values["vision_result_valid"])

        plc.values.update(vision_result_valid=False, ccd_trigger=1)  # PLC: read, clear, retrigger
        self.assertTrue(cycle.poll_once().ok)
        self.assertEqual(plc.values["ccd_equipment_status"], EquipmentStatus.RUNNING)

    def test_locate_hardware_failure_sets_ccd_error(self):
        plc = FakePlc(trigger=1)
        VisionCycle(plc, StubProvider(HardwareFailure("light off"))).poll_once()
        self.assertEqual(plc.values["ccd_equipment_status"], EquipmentStatus.ERROR)
        self.assertEqual(plc.values["vision_result_error_code"], ErrorCode.HARDWARE)

    def test_failed_commit_is_retried(self):
        plc = FakePlc(trigger=1)
        cycle = VisionCycle(plc, StubProvider([(5.0, 6.0)]))
        plc.fail_on_key = "vision_result_pose"
        with self.assertRaises(ConnectionError):
            cycle.poll_once()
        self.assertIsNotNone(cycle.pending)
        self.assertEqual(plc.values["ccd_trigger"], 0)
        self.assertIsNone(cycle.poll_once())  # pending result written, no new trigger
        self.assertIsNone(cycle.pending)
        self.assertTrue(plc.values["vision_result_valid"])
        self.assertEqual(plc.values["vision_result_pose"], [(5000, 6000), (0, 0)])

    def test_startup_reports_homing_then_running(self):
        plc = FakePlc()
        plc.connected = False
        cycle = VisionCycle(plc, StubProvider())
        cycle._ensure_ready()
        statuses = [v for k, v in plc.writes if k == "ccd_equipment_status"]
        self.assertEqual(statuses, [EquipmentStatus.HOMING, EquipmentStatus.RUNNING])
        self.assertTrue(cycle.provider.prepared)

    def test_startup_clears_vision_result_but_keeps_trigger(self):
        plc = FakePlc(trigger=1)
        plc.connected = False
        plc.values.update(
            vision_result_valid=True, vision_result_pose_count=2,
            vision_result_pose=[(100, 0), (0, 50)], vision_result_error_code=1,
        )
        cycle = VisionCycle(plc, StubProvider([(1.0, 2.0)]))
        cycle._ensure_ready()
        for key in (k for k in plc.config.nodes if k.startswith("vision_result_")):
            expected = [(0, 0), (0, 0)] if key == "vision_result_pose" else 0
            self.assertEqual(plc.values[key], expected, key)
        self.assertIs(plc.values["vision_result_valid"], False)
        self.assertEqual(plc.values["ccd_trigger"], 1)

        self.assertTrue(cycle.poll_once().ok)  # pending trigger served
        self.assertEqual(plc.values["ccd_trigger"], 0)

    def test_clear_only_once(self):
        plc = FakePlc()
        cycle = VisionCycle(plc, StubProvider())
        cycle._ensure_ready()
        plc.disconnect()
        plc.values["vision_result_valid"] = True
        cycle._ensure_ready()  # reconnect must not wipe a result the PLC has not read
        self.assertTrue(plc.values["vision_result_valid"])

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

    @staticmethod
    def shoot(path):
        provider = FixedPoseProvider(path)
        return provider.locate(provider.capture())

    def test_default_config(self):
        config = load_test_config()
        self.assertTrue(config.opcua_config.is_file())
        self.assertIn(config.pose_count, (0, 1, 2))

    def test_pose_count_selects_poses(self):
        poses = [{"x": 1, "y": 2}, {"x": 3, "y": 4}]
        path = self.write_config({"pose_count": 1, "poses": poses, "process_delay_ms": 0})
        self.assertEqual(self.shoot(path), [(0.001, 0.002)])  # mm, 1 = 0.001 mm

    def test_plc_receives_configured_ints(self):
        poses = [{"x": 1, "y": -1}, {"x": 32767, "y": -32768}]
        path = self.write_config({"pose_count": 2, "poses": poses, "process_delay_ms": 0})
        for unit_mm in (0.001, 0.01):
            with self.subTest(unit_mm=unit_mm):
                plc = FakePlc(trigger=1)
                provider = FixedPoseProvider(path, unit_mm=unit_mm)
                self.assertTrue(VisionCycle(plc, provider, unit_mm=unit_mm).poll_once().ok)
                self.assertEqual(plc.values["vision_result_pose"], [(1, -1), (32767, -32768)])

    def test_pose_count_zero_simulates_failure(self):
        path = self.write_config({"pose_count": 0, "poses": [], "error_code": 1})
        with self.assertRaises(VisionFailure) as ctx:
            self.shoot(path)
        self.assertEqual(ctx.exception.error_code, 1)

    def test_invalid_config(self):
        for data in (
            {"pose_count": 3, "poses": [{"x": 0, "y": 0}] * 3},
            {"pose_count": 2, "poses": [{"x": 0, "y": 0}]},
            {"pose_count": 0, "poses": [], "error_code": 0},
            {"pose_count": 1, "poses": [{"x": 1.5, "y": 0}]},  # INT only
            {"pose_count": 1, "poses": [{"x": 1.0, "y": 0}]},
            {"pose_count": 1, "poses": [{"x": "1", "y": 0}]},
            {"pose_count": 1, "poses": [{"x": True, "y": 0}]},
            {"pose_count": 1, "poses": [{"x": 32768, "y": 0}]},
        ):
            with self.subTest(data=data):
                with self.assertRaises(ValueError):
                    load_test_config(self.write_config(data))
                with self.assertRaises(VisionFailure) as ctx:
                    FixedPoseProvider(self.write_config(data)).capture()
                self.assertEqual(ctx.exception.error_code, ErrorCode.INTERNAL)


if __name__ == "__main__":
    unittest.main()
