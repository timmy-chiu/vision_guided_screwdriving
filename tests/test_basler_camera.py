import unittest

import numpy as np

from basler_camera import GRAB_ATTEMPTS, BaslerCamera, CameraError, list_cameras
from vision_config import CameraConfig


class FakeNode:
    def __init__(self, value=None, writable=True, on_execute=None):
        self.value = value
        self.writable = writable
        self.on_execute = on_execute
        self.history = []

    @property
    def Value(self):
        return self.value

    @Value.setter
    def Value(self, value):
        if isinstance(self.writable, tuple):  # (min, max) range
            low, high = self.writable
            if not low <= value <= high:
                raise RuntimeError(f"{value} out of range")
        self.value = value
        self.history.append(value)

    def Execute(self):
        self.on_execute()


class FakeGenicam:
    @staticmethod
    def IsAvailable(node):
        return True

    @staticmethod
    def IsWritable(node):
        return node.writable is not False


class FakeResult:
    def __init__(self, valid=True, ok=True, image=None):
        self.valid, self.ok, self.image = valid, ok, image
        self.released = False

    def IsValid(self):
        return self.valid

    def GrabSucceeded(self):
        return self.ok

    def GetErrorCode(self):
        return 0xE1000014

    def GetErrorDescription(self):
        return "simulated"

    def Release(self):
        self.released = True


class FakeDevice:
    def __init__(self, model, serial):
        self.model, self.serial = model, serial

    def GetModelName(self):
        return self.model

    def GetSerialNumber(self):
        return self.serial

    def GetIpAddress(self):
        return "192.168.20.2"


class FakeInstantCamera:
    """ace 2 features by default; classic=True gives acA2500-14gc names."""

    def __init__(self, device, classic=False):
        self.device = device
        self.opened = self.grabbing = False
        self.triggers = 0
        self.results = []  # what RetrieveResult hands out after a trigger
        self.stale = []    # already queued before the trigger
        self.user_set_loaded = False
        self.nodes = {
            "ExposureAuto": FakeNode("Continuous"),
            "GainAuto": FakeNode("Continuous"),
            "PixelFormat": FakeNode("BayerRG8"),
            "AcquisitionMode": FakeNode("Continuous"),
            "TriggerSelector": FakeNode("FrameStart"),
            "TriggerMode": FakeNode("Off"),
            "TriggerSource": FakeNode("Line1"),
            "UserSetSelector": FakeNode("Default"),
            "UserSetLoad": FakeNode(on_execute=self._load_user_set),
        }
        if classic:
            self.nodes.update(ExposureTimeAbs=FakeNode(5000.0, (35.0, 9999990.0)),
                              GainRaw=FakeNode(0))
        else:
            self.nodes.update(ExposureTime=FakeNode(5000.0, (21.0, 10000000.0)),
                              Gain=FakeNode(0.0, (0.0, 24.0)))

    def _load_user_set(self):
        self.user_set_loaded = True

    def GetNodeMap(self):
        camera = self

        class NodeMap:
            def GetNode(self, name):
                if name not in camera.nodes:
                    raise RuntimeError("Node not existing")
                return camera.nodes[name]

        return NodeMap()

    def Open(self):
        self.opened = True

    def Close(self):
        self.opened = False

    def DestroyDevice(self):
        pass

    def StartGrabbing(self, strategy):
        self.grabbing = True

    def StopGrabbing(self):
        self.grabbing = False

    def WaitForFrameTriggerReady(self, timeout, handling):
        return True

    def ExecuteSoftwareTrigger(self):
        self.triggers += 1

    def RetrieveResult(self, timeout, handling):
        if timeout == 0:
            return self.stale.pop(0) if self.stale else FakeResult(valid=False)
        return self.results.pop(0) if self.results else FakeResult(valid=False)


class FakePylon:
    TimeoutHandling_Return = 0
    TimeoutHandling_ThrowException = 1
    GrabStrategy_OneByOne = 0
    PixelType_BGR8packed = "BGR8"
    OutputBitAlignment_MsbAligned = 0

    def __init__(self, devices=(("a2A3536-9gcPRO", "40000001"),), classic=False, open_error=None):
        pylon = self
        self.devices = [FakeDevice(*d) for d in devices]
        self.cameras = []

        class Factory:
            def EnumerateDevices(self):
                return list(pylon.devices)

            def CreateDevice(self, device):
                return device

        class TlFactory:
            @staticmethod
            def GetInstance():
                return Factory()

        def instant_camera(device):
            camera = FakeInstantCamera(device, classic)
            if open_error:
                def fail():
                    raise RuntimeError(open_error)
                camera.Open = fail
            pylon.cameras.append(camera)
            return camera

        class Converter:
            def Convert(self, result):
                class Image:
                    def GetArray(self):
                        return result.image
                return Image()

        self.TlFactory = TlFactory
        self.InstantCamera = instant_camera
        self.ImageFormatConverter = Converter


def bgr(value=0):
    return np.full((4, 6, 3), value, np.uint8)


class BaslerCameraTests(unittest.TestCase):
    def open(self, config=CameraConfig(), **pylon_args):
        pylon = FakePylon(**pylon_args)
        camera = BaslerCamera(config, pylon=pylon, genicam=FakeGenicam())
        camera.open()
        self.addCleanup(camera.close)
        return camera, pylon.cameras[-1]

    def test_open_sets_software_trigger(self):
        camera, fake = self.open()
        self.assertTrue(camera.is_open and fake.grabbing)
        self.assertEqual(camera.info.model, "a2A3536-9gcPRO")
        self.assertEqual(fake.nodes["TriggerMode"].value, "On")
        self.assertEqual(fake.nodes["TriggerSource"].value, "Software")
        # null settings leave the camera alone
        self.assertEqual(fake.nodes["ExposureAuto"].value, "Continuous")
        self.assertEqual(fake.nodes["PixelFormat"].history, [])

    def test_close_leaves_the_trigger_off(self):
        # Otherwise pylon Viewer streams nothing until the camera is restarted.
        camera, fake = self.open()
        camera.close()
        self.assertEqual(fake.nodes["TriggerMode"].history, ["On", "Off"])
        self.assertFalse(fake.opened or fake.grabbing or camera.is_open)

    def test_close_when_unplugged(self):
        camera, fake = self.open()
        fake.nodes["TriggerMode"].writable = ("gone", "gone")  # setting it raises
        camera.close()
        self.assertFalse(fake.opened or camera.is_open)

    def test_ace2_exposure_and_gain(self):
        _, fake = self.open(CameraConfig(exposure_us=8000, gain_db=3.5, pixel_format="BayerRG8"))
        self.assertEqual(fake.nodes["ExposureAuto"].value, "Off")
        self.assertEqual(fake.nodes["ExposureTime"].value, 8000.0)
        self.assertEqual(fake.nodes["Gain"].value, 3.5)
        self.assertEqual(fake.nodes["PixelFormat"].history, ["BayerRG8"])

    def test_ace_classic_exposure_name(self):
        _, fake = self.open(CameraConfig(exposure_us=8000), devices=[("acA2500-14gc", "2")],
                            classic=True)
        self.assertEqual(fake.nodes["ExposureTimeAbs"].value, 8000.0)

    def test_ace_classic_gain_in_db_unsupported(self):
        pylon = FakePylon(devices=[("acA2500-14gc", "2")], classic=True)
        camera = BaslerCamera(CameraConfig(gain_db=2), pylon=pylon, genicam=FakeGenicam())
        with self.assertRaisesRegex(CameraError, "gain_db"):
            camera.open()
        self.assertFalse(camera.is_open)
        self.assertFalse(pylon.cameras[0].opened)

    def test_settings_readout(self):
        camera, fake = self.open(classic=True)
        self.assertEqual(camera.settings(), {"exposure_us": 5000.0, "gain": 0.0})
        balance = {"Red": 1.516, "Green": 1.0, "Blue": 1.266}
        selector = fake.nodes["BalanceRatioSelector"] = FakeNode("Green")

        class Ratio(FakeNode):
            Value = property(lambda self: balance[selector.value])

        fake.nodes["BalanceRatioAbs"] = Ratio()
        self.assertEqual(camera.settings(), {
            "exposure_us": 5000.0, "gain": 0.0,
            "balance_red": 1.516, "balance_green": 1.0, "balance_blue": 1.266,
        })
        camera.close()
        self.assertEqual(camera.settings(), {})

    def test_rejected_value(self):
        pylon = FakePylon()
        camera = BaslerCamera(CameraConfig(gain_db=40), pylon=pylon, genicam=FakeGenicam())
        with self.assertRaisesRegex(CameraError, "Gain"):
            camera.open()

    def test_user_set_loaded_first(self):
        _, fake = self.open(CameraConfig(user_set="UserSet1"))
        self.assertTrue(fake.user_set_loaded)
        self.assertEqual(fake.nodes["UserSetSelector"].value, "UserSet1")

    def test_white_balance(self):
        for classic, name in ((False, "BalanceRatio"), (True, "BalanceRatioAbs")):
            with self.subTest(name=name):
                pylon = FakePylon(classic=classic)
                make, written = pylon.InstantCamera, {}

                def with_balance(device):
                    fake = make(device)
                    selector = fake.nodes["BalanceRatioSelector"] = FakeNode("Green")
                    fake.nodes["BalanceWhiteAuto"] = FakeNode("Continuous")

                    class Ratio(FakeNode):
                        Value = property(
                            lambda self: written[selector.value],
                            lambda self, value: written.update({selector.value: value}),
                        )

                    fake.nodes[name] = Ratio()
                    return fake

                pylon.InstantCamera = with_balance
                camera = BaslerCamera(CameraConfig(white_balance_rgb=[1.98, 1.5, 1.9]),
                                      pylon=pylon, genicam=FakeGenicam())
                camera.open()
                self.addCleanup(camera.close)
                self.assertEqual(written, {"Red": 1.98, "Green": 1.5, "Blue": 1.9})
                self.assertEqual(pylon.cameras[0].nodes["BalanceWhiteAuto"].value, "Off")

    def test_white_balance_on_a_mono_camera(self):
        camera = BaslerCamera(CameraConfig(white_balance_rgb=[1, 1, 1]), pylon=FakePylon(),
                              genicam=FakeGenicam())
        with self.assertRaisesRegex(CameraError, "BalanceRatioSelector"):
            camera.open()

    def test_select_by_serial(self):
        devices = [("acA2500-14gc", "111"), ("a2A3536-9gcPRO", "222")]
        camera, _ = self.open(CameraConfig(serial_number="222"), devices=devices)
        self.assertEqual(camera.info.serial_number, "222")
        pylon = FakePylon(devices=devices)
        missing = BaslerCamera(CameraConfig(serial_number="333"), pylon=pylon,
                               genicam=FakeGenicam())
        with self.assertRaisesRegex(CameraError, "333 not found.*111"):
            missing.open()

    def test_no_camera_or_busy(self):
        for args, message in (({"devices": []}, "no Basler camera"),
                              ({"open_error": "device in use"}, "pylon Viewer")):
            camera = BaslerCamera(CameraConfig(), pylon=FakePylon(**args), genicam=FakeGenicam())
            with self.subTest(args=args), self.assertRaisesRegex(CameraError, message):
                camera.open()
            self.assertFalse(camera.is_open)

    def test_grab_returns_bgr_copy(self):
        camera, fake = self.open()
        source = bgr(7)
        result = FakeResult(image=source)
        fake.results.append(result)
        image = camera.grab()
        self.assertEqual(fake.triggers, 1)
        self.assertTrue(result.released)
        np.testing.assert_array_equal(image, source)
        source[:] = 0  # pylon reuses its buffers
        self.assertEqual(int(image[0, 0, 0]), 7)

    def test_grab_drops_stale_picture(self):
        camera, fake = self.open()
        stale = FakeResult(image=bgr(1))
        fake.stale.append(stale)
        fake.results.append(FakeResult(image=bgr(2)))
        self.assertEqual(int(camera.grab()[0, 0, 0]), 2)
        self.assertTrue(stale.released)

    def test_grab_failures(self):
        camera, fake = self.open()
        with self.assertRaisesRegex(CameraError, "grab_timeout_ms"):
            camera.grab()  # nothing arrives
        self.assertEqual(fake.triggers, 1)  # only incomplete pictures are taken again
        fake.results.append(FakeResult(image=np.zeros((4, 6), np.uint8)))
        with self.assertRaisesRegex(CameraError, "BGR"):
            camera.grab()

    def test_incomplete_picture_is_taken_again(self):
        camera, fake = self.open()
        failed = FakeResult(ok=False)
        fake.results += [failed, FakeResult(image=bgr(5))]
        with self.assertLogs("basler_camera", "WARNING"):
            self.assertEqual(int(camera.grab()[0, 0, 0]), 5)
        self.assertEqual(fake.triggers, 2)
        self.assertTrue(failed.released)

    def test_gives_up_when_every_picture_is_incomplete(self):
        camera, fake = self.open()
        failed = [FakeResult(ok=False) for _ in range(GRAB_ATTEMPTS)]
        fake.results += failed
        with self.assertLogs("basler_camera", "WARNING"), \
                self.assertRaisesRegex(CameraError, "simulated.*in a row"):
            camera.grab()
        self.assertEqual(fake.triggers, GRAB_ATTEMPTS)
        self.assertTrue(all(result.released for result in failed))

    def test_grab_when_unplugged(self):
        camera, fake = self.open()

        def unplugged():
            raise RuntimeError("device removed")

        fake.ExecuteSoftwareTrigger = unplugged
        with self.assertRaisesRegex(CameraError, "device removed"):
            camera.grab()
        camera.close()
        self.assertFalse(camera.is_open)
        with self.assertRaises(CameraError):
            camera.grab()

    def test_list_cameras(self):
        cameras = list_cameras(FakePylon(devices=[("acA2500-14gc", "9")]))
        self.assertEqual([(c.model, c.serial_number) for c in cameras], [("acA2500-14gc", "9")])


if __name__ == "__main__":
    unittest.main()
