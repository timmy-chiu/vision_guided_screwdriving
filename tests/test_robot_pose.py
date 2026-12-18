import base64
import hashlib
import json
import math
import re
import threading
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from robot_pose import (
    AbbRwsReader,
    RobotPoseError,
    parse_robtarget,
    quaternion_to_euler_zyx_deg,
)
from vision_config import RobotConfig


def quaternion(ez, ey, ex):
    """w, x, y, z of Rz(ez) Ry(ey) Rx(ex), angles in degrees."""
    def axis(angle, index):
        half = math.radians(angle) / 2
        q = [math.cos(half), 0.0, 0.0, 0.0]
        q[index] = math.sin(half)
        return q

    def multiply(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]

    return multiply(multiply(axis(ez, 3), axis(ey, 2)), axis(ex, 1))


def robtarget(x="364.35", y="-12.5", z="594", q=(1, 0, 0, 0)):
    return {
        "_type": "ms-robtargets", "_title": "robtarget",
        "x": x, "y": y, "z": z,
        "q1": str(q[0]), "q2": str(q[1]), "q3": str(q[2]), "q4": str(q[3]),
    }


class EulerTests(unittest.TestCase):
    def test_round_trip(self):
        for angles in ((0, 0, 0), (90, 0, 0), (0, 0, 30), (30, -20, 170), (-135, 45, -179)):
            with self.subTest(angles=angles):
                result = quaternion_to_euler_zyx_deg(*quaternion(*angles))
                for got, want in zip(result, angles):
                    self.assertAlmostEqual(got, want, places=9)

    def test_unnormalised_and_invalid(self):
        self.assertAlmostEqual(quaternion_to_euler_zyx_deg(2, 0, 0, 0)[0], 0.0)
        with self.assertRaises(ValueError):
            quaternion_to_euler_zyx_deg(0, 0, 0, 0)


class ParseTests(unittest.TestCase):
    def test_rws1_and_rws2_layouts(self):
        q = quaternion(90, 0, 180)
        for payload in (
            {"_embedded": {"_state": [robtarget(q=q)]}},  # RWS 1.0 (json=1)
            {"state": [robtarget(q=q)]},                  # RWS 2.0
        ):
            pose = parse_robtarget(payload)
            self.assertEqual((pose.x_mm, pose.y_mm, pose.z_mm), (364.35, -12.5, 594.0))
            self.assertAlmostEqual(pose.ez_deg, 90.0, places=6)
            self.assertAlmostEqual(abs(pose.ex_deg), 180.0, places=6)
            self.assertIn("X=364.350 Y=-12.500", pose.as_text())

    def test_bad_answers(self):
        for payload in (
            None, [], {}, {"state": []},
            {"state": [dict(robtarget(), _type="ms-jointtarget")]},
            {"state": [{k: v for k, v in robtarget().items() if k != "q4"}]},
            {"state": [robtarget(x="nan")]},
            {"state": [robtarget(x="abc")]},
            {"state": [robtarget(q=(0, 0, 0, 0))]},
        ):
            with self.subTest(payload=payload), self.assertRaises(RobotPoseError):
                parse_robtarget(payload)


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        pass


class FakeOpener:
    def __init__(self, answer):
        self.answer, self.requests = answer, []

    def open(self, request, timeout):
        self.requests.append(request)
        if isinstance(self.answer, Exception):
            raise self.answer
        return FakeResponse(self.answer)


class ReaderTests(unittest.TestCase):
    def reader(self, answer, **settings):
        opener = FakeOpener(answer)
        config = RobotConfig(**{"rws_url": "https://192.168.125.1/", **settings})
        return AbbRwsReader(config, opener=opener), opener

    def test_rws2_request(self):
        body = json.dumps({"state": [robtarget()]}).encode()
        reader, opener = self.reader(body, tool="tScrew 1", password="pw")
        self.assertEqual(reader.read().x_mm, 364.35)
        request = opener.requests[0]
        self.assertEqual(
            request.full_url,
            "https://192.168.125.1/rw/motionsystem/mechunits/ROB_1/robtarget"
            "?tool=tScrew+1&wobj=wobj0&coordinate=Base",
        )
        self.assertEqual(request.get_header("Accept"), "application/hal+json;v=2.0")
        login = base64.b64encode(b"Default User:pw").decode()
        self.assertEqual(request.get_header("Authorization"), f"Basic {login}")

    def test_rws1_url_asks_for_json(self):
        reader, _ = self.reader(b"", rws_url="http://192.168.125.1")
        self.assertTrue(reader.url.endswith("&json=1"))

    def test_errors(self):
        refused = urllib.error.HTTPError("u", 401, "Unauthorized", {}, None)
        bad_tool = urllib.error.HTTPError("u", 400, "Bad Request", {}, None)
        for answer, text in (
            (refused, "username/password"),
            (bad_tool, "mechunit/tool/wobj"),
            (urllib.error.URLError("timed out"), "cannot reach"),
            (TimeoutError("timed out"), "cannot reach"),
            (b"<html/>", "did not answer JSON"),
        ):
            reader, _ = self.reader(answer)
            with self.subTest(text=text), self.assertRaisesRegex(RobotPoseError, text):
                reader.read()

    def test_logout_only_after_a_login(self):
        reader, opener = self.reader(urllib.error.URLError("down"))
        with self.assertRaises(RobotPoseError):
            reader.read()
        reader.close()
        self.assertEqual(len(opener.requests), 1)  # no logout attempt

    def test_needs_url(self):
        with self.assertRaises(ValueError):
            AbbRwsReader(RobotConfig())


class DigestController(BaseHTTPRequestHandler):
    """RWS 1.0 stand-in: digest login, then a session cookie."""

    realm, nonce, user, password = "validusers@robapi.abb", "abc123", "Default User", "robotics"
    logins = 0
    paths: list = []

    def log_message(self, *args):
        pass

    def _authorised(self):
        if "-http-session-=s1" in (self.headers.get("Cookie") or ""):
            return True
        header = self.headers.get("Authorization") or ""
        if not header.startswith("Digest "):
            return False
        fields = {k: a or b for k, a, b in re.findall(r'(\w+)=(?:"([^"]*)"|([^,\s]*))', header)}

        def md5(text):
            return hashlib.md5(text.encode()).hexdigest()

        ha1 = md5(f"{self.user}:{self.realm}:{self.password}")
        ha2 = md5(f"GET:{fields.get('uri')}")
        expected = md5(
            f"{ha1}:{self.nonce}:{fields.get('nc')}:{fields.get('cnonce')}:auth:{ha2}"
        )
        if fields.get("response") != expected:
            return False
        type(self).logins += 1
        return True

    def do_GET(self):
        type(self).paths.append(self.path)
        if not self._authorised():
            self.send_response(401)
            self.send_header(
                "WWW-Authenticate",
                f'Digest realm="{self.realm}", nonce="{self.nonce}", qop="auth"',
            )
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b"" if self.path == "/logout" else json.dumps(
            {"_embedded": {"_state": [robtarget(q=quaternion(0, 0, 180))]}}
        ).encode()
        self.send_response(200)
        self.send_header("Set-Cookie", "-http-session-=s1; path=/")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class DigestLoginTests(unittest.TestCase):
    def test_login_once_then_cookie(self):
        DigestController.logins, DigestController.paths = 0, []
        server = ThreadingHTTPServer(("127.0.0.1", 0), DigestController)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}"

        with AbbRwsReader(RobotConfig(rws_url=url)) as reader:
            self.assertEqual(reader.read().z_mm, 594.0)
            self.assertEqual(reader.read().y_mm, -12.5)
        self.assertEqual(DigestController.logins, 1)  # second read rode on the cookie
        self.assertEqual(DigestController.paths[-1], "/logout")

        with AbbRwsReader(RobotConfig(rws_url=url, password="wrong")) as reader:
            with self.assertRaisesRegex(RobotPoseError, "401"):
                reader.read()


if __name__ == "__main__":
    unittest.main()
