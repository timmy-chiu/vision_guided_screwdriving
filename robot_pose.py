"""ABB robot TCP position over Robot Web Services (RWS), read at the moment a
calibration picture is taken. Standard library only, nothing to install.

  http://<ip>   IRC5 / RobotWare 6: RWS 1.0, digest login
  https://<ip>  OmniCore / RobotWare 7: RWS 2.0, basic login; the controller's
                self-signed certificate is accepted unless robot.verify_tls

Settings: the robot section of configs/config.json.

  python robot_pose.py      print the current position once (connection test)
"""

from __future__ import annotations

import argparse
import base64
import http.cookiejar
import json
import math
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import quote, urlencode

from vision_config import CONFIG_PATH, RobotConfig, load_config

TIMEOUT_S = 3.0


class RobotPoseError(RuntimeError):
    """Controller unreachable, login refused, or an answer without a position."""


@dataclass(frozen=True)
class RobotPose:
    """TCP of robot.tool in robot.coordinate. Angles are ABB's Euler ZYX:
    R = Rz(EZ) Ry(EY) Rx(EX), as the FlexPendant shows them."""

    x_mm: float
    y_mm: float
    z_mm: float
    ez_deg: float
    ey_deg: float
    ex_deg: float

    def as_text(self) -> str:
        return (
            f"X={self.x_mm:.3f} Y={self.y_mm:.3f} Z={self.z_mm:.3f} mm  "
            f"EZ={self.ez_deg:.3f} EY={self.ey_deg:.3f} EX={self.ex_deg:.3f} deg"
        )


def quaternion_to_euler_zyx_deg(
    q1: float, q2: float, q3: float, q4: float
) -> tuple[float, float, float]:
    """ABB orientation q1..q4 (w, x, y, z) -> (EZ, EY, EX) in degrees."""
    norm = math.sqrt(q1 * q1 + q2 * q2 + q3 * q3 + q4 * q4)
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("orientation quaternion is zero or not a number")
    w, x, y, z = (value / norm for value in (q1, q2, q3, q4))
    ex = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    ey = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    ez = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return math.degrees(ez), math.degrees(ey), math.degrees(ex)


def parse_robtarget(payload: Any) -> RobotPose:
    """RWS 1.0 puts the robtarget in _embedded._state, RWS 2.0 in state.
    The numbers arrive as text."""
    states = None
    if isinstance(payload, dict):
        states = payload.get("state") or (payload.get("_embedded") or {}).get("_state")
    if (
        not isinstance(states, list)
        or not states
        or not isinstance(states[0], dict)
        or states[0].get("_type") != "ms-robtargets"
    ):
        raise RobotPoseError("the controller answered without a robtarget")
    state = states[0]
    try:
        x, y, z, q1, q2, q3, q4 = (
            float(state[key]) for key in ("x", "y", "z", "q1", "q2", "q3", "q4")
        )
        if not all(math.isfinite(value) for value in (x, y, z)):
            raise ValueError("position is not a number")
        ez, ey, ex = quaternion_to_euler_zyx_deg(q1, q2, q3, q4)
    except (KeyError, TypeError, ValueError) as exc:
        raise RobotPoseError(f"invalid robtarget from the controller: {exc}") from exc
    return RobotPose(x, y, z, ez, ey, ex)


class AbbRwsReader:
    """One RWS login (session cookie) reused for every read()."""

    def __init__(self, config: RobotConfig, *, opener: Any = None) -> None:
        if not config.rws_url:
            raise ValueError("robot.rws_url is not set")
        self._config = config
        self._base = config.rws_url.rstrip("/")
        self._rws2 = self._base.lower().startswith("https://")
        self._opener = opener if opener is not None else self._build_opener()
        self._logged_in = False

    @property
    def url(self) -> str:
        query = {
            "tool": self._config.tool,
            "wobj": self._config.wobj,
            "coordinate": self._config.coordinate,
        }
        if not self._rws2:
            query["json"] = "1"  # RWS 1.0 answers XML without it
        mechunit = quote(self._config.mechunit, safe="")
        return f"{self._base}/rw/motionsystem/mechunits/{mechunit}/robtarget?{urlencode(query)}"

    def _build_opener(self) -> Any:
        cookies = urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
        if self._rws2:
            context = ssl.create_default_context()
            if not self._config.verify_tls:
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
            return urllib.request.build_opener(cookies, urllib.request.HTTPSHandler(context=context))
        passwords = urllib.request.HTTPPasswordMgrWithDefaultRealm()
        passwords.add_password(None, self._base, self._config.username, self._config.password)
        return urllib.request.build_opener(cookies, urllib.request.HTTPDigestAuthHandler(passwords))

    def _request(self, url: str) -> urllib.request.Request:
        request = urllib.request.Request(url)
        if self._rws2:
            login = f"{self._config.username}:{self._config.password}".encode("utf-8")
            request.add_header("Authorization", "Basic " + base64.b64encode(login).decode("ascii"))
            request.add_header("Accept", "application/hal+json;v=2.0")
        return request

    def read(self) -> RobotPose:
        try:
            with self._opener.open(self._request(self.url), timeout=TIMEOUT_S) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            hint = (
                "login refused: check robot.username/password"
                if exc.code == 401
                else "check robot.mechunit/tool/wobj names"
            )
            raise RobotPoseError(f"{self._base}: HTTP {exc.code} {exc.reason} ({hint})") from exc
        except (urllib.error.URLError, OSError) as exc:  # also timeouts
            reason = getattr(exc, "reason", exc)
            raise RobotPoseError(f"cannot reach {self._base}: {reason}") from exc
        except ValueError as exc:  # not JSON / not UTF-8
            raise RobotPoseError(f"{self._base} did not answer JSON: {exc}") from exc
        self._logged_in = True
        return parse_robtarget(payload)

    def close(self) -> None:
        """Log out so the controller frees the session (it allows only a few)."""
        if not self._logged_in:
            return
        self._logged_in = False
        try:
            self._opener.open(self._request(f"{self._base}/logout"), timeout=TIMEOUT_S).close()
        except Exception:  # noqa: BLE001 - best effort; the session also times out
            pass

    def __enter__(self) -> AbbRwsReader:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(CONFIG_PATH), help="configs/config.json")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config).robot
    except (OSError, ValueError) as exc:
        print(f"invalid {args.config}: {exc}")
        return 2
    if not config.rws_url:
        print(f"robot.rws_url is not set in {args.config}")
        return 2
    print(f"{config.rws_url}  {config.mechunit} tool={config.tool} wobj={config.wobj} "
          f"coordinate={config.coordinate}")
    with AbbRwsReader(config) as reader:
        try:
            print(reader.read().as_text())
        except RobotPoseError as exc:
            print(exc)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
