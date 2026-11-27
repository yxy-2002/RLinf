# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""ZMQ client for the ``r1_rlinf_bridge`` ROS 2 node.

The bridge runs in the synrobot container (ROS 2 Jazzy, Python 3.12) and is the
only process that touches ROS. This client keeps RLinf on Python 3.11:

* ``cmd`` (REQ/REP, JSON): ``hello``, ``heartbeat``, ``arm_target``,
  ``hand_target``, ``reset_home``, ``bye``.
* ``state`` (PUB/SUB, JSON, 100 Hz): FK, hand state, wrench, mux routes, reset
  state. A background thread keeps only the newest message.

The bridge stops all robot outputs when it hears nothing for 0.3 s, so a
heartbeat thread keeps the session alive between environment steps.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Optional

import numpy as np

from rlinf.utils.logging import get_logger

# Replies that mean the bridge no longer knows this session (bridge restarted,
# or the watchdog fired). A new ``hello`` re-anchors the arm at the measured TCP.
SESSION_ERRORS = frozenset({"no_session", "stale_session", "client_lost"})


class BridgeError(RuntimeError):
    """The bridge refused a request or reported a failure."""


class BridgeTimeout(BridgeError):
    """The bridge did not answer in time (not running, or stuck)."""


class BridgeStateStale(BridgeError):
    """No fresh state message from the bridge."""


class BridgeClient:
    """Thread-safe client for one bridge session.

    Args:
        host: Bridge address (the bridge listens on 127.0.0.1 only).
        cmd_port: REQ/REP command port.
        state_port: PUB/SUB state port.
        step_frequency: Nominal arm target rate, sent in ``hello`` as the
            bridge's initial interpolation period.
        request_timeout: Seconds to wait for each command reply.
        state_timeout: State older than this (local receive time) is stale.
        heartbeat_period: Send a heartbeat when no request went out for this
            long. Must stay well below the bridge's 0.3 s watchdog.
        session: Session name; a unique one is generated when omitted.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        cmd_port: int = 5590,
        state_port: int = 5591,
        step_frequency: float = 10.0,
        request_timeout: float = 0.2,
        state_timeout: float = 0.5,
        heartbeat_period: float = 0.1,
        session: Optional[str] = None,
    ):
        import zmq

        if heartbeat_period <= 0 or heartbeat_period >= 0.3:
            raise ValueError("heartbeat_period must be in (0, 0.3) s")
        self._zmq = zmq
        self._logger = get_logger()
        self._cmd_addr = f"tcp://{host}:{cmd_port}"
        self._state_addr = f"tcp://{host}:{state_port}"
        self._step_frequency = float(step_frequency)
        self._request_timeout_ms = max(1, int(request_timeout * 1000))
        self._state_timeout = float(state_timeout)
        self._heartbeat_period = float(heartbeat_period)
        self.session = session or f"rlinf-{os.getpid()}-{time.time_ns()}"

        self._ctx = zmq.Context()
        self._req_lock = threading.Lock()
        self._req = None
        self._last_request = 0.0
        self._arm_seq = 0
        self._hand_seq = 0
        self._reset_seq = 0

        self._state_lock = threading.Lock()
        self._state: Optional[dict[str, Any]] = None
        self._state_received = 0.0
        self._prev_tcp: Optional[tuple[int, np.ndarray]] = None
        self._tcp_vel = np.zeros(6)

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.hello_reply: Optional[dict[str, Any]] = None
        self.heartbeat_error: Optional[str] = None
        self._started = False

    # ------------------------------------------------------------ lifecycle
    def start(self, wait_state: float = 2.0) -> dict[str, Any]:
        """Connect, wait for the first state message and open a session."""
        if self._started:
            raise RuntimeError("BridgeClient already started")
        self._started = True
        self._open_req()
        state_thread = threading.Thread(
            target=self._state_loop, name="r1-bridge-state", daemon=True
        )
        state_thread.start()
        self._threads.append(state_thread)
        self.wait_for_state(wait_state)
        self.hello()
        heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, name="r1-bridge-heartbeat", daemon=True
        )
        heartbeat_thread.start()
        self._threads.append(heartbeat_thread)
        return self.hello_reply

    def close(self) -> None:
        """End the session (``bye``) and release sockets. Safe to call twice."""
        if self._stop.is_set():
            return
        self._stop.set()
        for thread in self._threads:
            thread.join(timeout=1.0)
        try:
            if self._req is not None:
                self._request({"op": "bye", "session": self.session})
        except BridgeError:
            pass  # The bridge drops the session by itself after 0.3 s.
        finally:
            if self._req is not None:
                self._req.close(0)
                self._req = None
            self._ctx.destroy(linger=0)

    # ------------------------------------------------------------- requests
    def _open_req(self) -> None:
        zmq = self._zmq
        if self._req is not None:
            self._req.close(0)
        self._req = self._ctx.socket(zmq.REQ)
        self._req.setsockopt(zmq.LINGER, 0)
        self._req.setsockopt(zmq.RCVTIMEO, self._request_timeout_ms)
        self._req.setsockopt(zmq.SNDTIMEO, self._request_timeout_ms)
        self._req.connect(self._cmd_addr)

    def _request(self, req: dict[str, Any]) -> dict[str, Any]:
        with self._req_lock:
            if self._req is None:
                raise BridgeError("bridge client is closed")
            try:
                self._req.send(json.dumps(req).encode())
                reply = json.loads(self._req.recv())
            except self._zmq.Again as exc:
                self._open_req()  # A REQ socket is unusable after a missed reply.
                raise BridgeTimeout(
                    f"bridge did not answer {req['op']!r} within "
                    f"{self._request_timeout_ms} ms ({self._cmd_addr})"
                ) from exc
            self._last_request = time.monotonic()
            return reply

    def call(self, op: str, rehello: bool = True, **fields: Any) -> dict[str, Any]:
        """Send one request in this session and return the reply.

        If the bridge lost the session (restart or watchdog), say ``hello``
        again once and retry; the bridge then re-anchors the arm at the
        measured TCP, so the retry cannot make the arm jump.
        """
        reply = self._request({"op": op, "session": self.session, **fields})
        if rehello and not reply.get("ok") and reply.get("error") in SESSION_ERRORS:
            self._logger.warning(
                "R1 bridge lost the session (%s); saying hello again.",
                reply.get("error"),
            )
            self.hello()
            reply = self._request({"op": op, "session": self.session, **fields})
        return reply

    def hello(self) -> dict[str, Any]:
        reply = self._request(
            {
                "op": "hello",
                "session": self.session,
                "step_frequency": self._step_frequency,
            }
        )
        if not reply.get("ok"):
            raise BridgeError(f"bridge refused hello: {reply}")
        self.hello_reply = reply
        return reply

    @property
    def dry_run(self) -> bool:
        return bool(self.hello_reply and self.hello_reply.get("dry_run"))

    def arm_target(self, pose: np.ndarray) -> dict[str, Any]:
        """Send a left TCP target ``[x, y, z, qx, qy, qz, qw]`` (base_link)."""
        pose = np.asarray(pose, dtype=float).reshape(-1)
        if pose.shape != (7,) or not np.all(np.isfinite(pose)):
            raise ValueError(f"arm target must be 7 finite values, got {pose}")
        self._arm_seq += 1
        return self.call("arm_target", seq=self._arm_seq, pose=pose.tolist())

    def hand_target(self, q: np.ndarray) -> dict[str, Any]:
        """Send a hand target in RLinf Ruiyan order, normalized 0 (open) to 1."""
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape != (6,) or not np.all(np.isfinite(q)):
            raise ValueError(f"hand target must be 6 finite values, got {q}")
        self._hand_seq += 1
        return self.call("hand_target", seq=self._hand_seq, q=np.clip(q, 0, 1).tolist())

    def reset_home(self, timeout: float = 45.0, poll: float = 0.05) -> dict[str, Any]:
        """Ask the bridge to move both arms to ``initial`` and wait for it.

        Returns the final ``reset`` record of the state stream. Raises
        :class:`BridgeError` when the bridge refuses, the reset fails or it
        does not finish within ``timeout``.
        """
        self._reset_seq += 1
        seq = self._reset_seq
        reply = self.call("reset_home", seq=seq)
        if not reply.get("ok"):
            raise BridgeError(f"bridge refused reset_home: {reply.get('error')}")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            reset = self.latest_state()["reset"]
            if reset.get("seq") == seq and reset.get("state") in ("done", "failed"):
                if reset["state"] == "failed":
                    raise BridgeError(
                        f"reset to initial failed: {reset.get('message')}"
                    )
                return reset
            time.sleep(poll)
        raise BridgeError(f"reset to initial did not finish within {timeout} s")

    # --------------------------------------------------------------- state
    def _state_loop(self) -> None:
        zmq = self._zmq
        sub = self._ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.LINGER, 0)
        sub.setsockopt(zmq.CONFLATE, 1)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(self._state_addr)
        try:
            while not self._stop.is_set():
                if not sub.poll(100):
                    continue
                try:
                    state = json.loads(sub.recv())
                except (ValueError, zmq.ZMQError) as exc:
                    self._logger.warning("Bad R1 bridge state message: %s", exc)
                    continue
                self._on_state(state, time.monotonic())
        finally:
            sub.close(0)

    def _on_state(self, state: dict[str, Any], received: float) -> None:
        tcp = state.get("tcp_left")
        stamp = state.get("t_mono_ns")
        vel = self._tcp_vel
        if tcp is not None and stamp is not None:
            tcp = np.asarray(tcp, dtype=float)
            if self._prev_tcp is not None:
                dt = (stamp - self._prev_tcp[0]) * 1e-9
                if 1e-4 < dt < 0.2:
                    from scipy.spatial.transform import Rotation as R

                    prev = self._prev_tcp[1]
                    lin = (tcp[:3] - prev[:3]) / dt
                    ang = (
                        R.from_quat(tcp[3:]) * R.from_quat(prev[3:]).inv()
                    ).as_rotvec() / dt
                    # Light smoothing: FK arrives at ~100 Hz with stamp jitter.
                    vel = 0.7 * self._tcp_vel + 0.3 * np.concatenate([lin, ang])
            self._prev_tcp = (stamp, tcp)
        with self._state_lock:
            self._state = state
            self._state_received = received
            self._tcp_vel = vel

    def wait_for_state(self, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._state_lock:
                if self._state is not None:
                    return self._state
            time.sleep(0.01)
        raise BridgeStateStale(
            f"no state from the R1 bridge on {self._state_addr} within {timeout} s "
            "(is r1_rlinf_bridge running?)"
        )

    def latest_state(self, max_age: Optional[float] = None) -> dict[str, Any]:
        """Return the newest state message; raise if it is older than ``max_age``."""
        max_age = self._state_timeout if max_age is None else max_age
        with self._state_lock:
            state, received = self._state, self._state_received
        if state is None:
            raise BridgeStateStale("no state received from the R1 bridge yet")
        age = time.monotonic() - received
        if age > max_age:
            raise BridgeStateStale(
                f"R1 bridge state is {age:.2f} s old (limit {max_age:.2f} s)"
            )
        return state

    def tcp_velocity(self) -> np.ndarray:
        """Smoothed left TCP twist ``[vx, vy, vz, wx, wy, wz]`` in base_link."""
        with self._state_lock:
            return self._tcp_vel.copy()

    # ----------------------------------------------------------- heartbeat
    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self._heartbeat_period / 2):
            if time.monotonic() - self._last_request < self._heartbeat_period:
                continue
            try:
                reply = self.call("heartbeat")
                self.heartbeat_error = None if reply.get("ok") else reply.get("error")
            except BridgeError as exc:
                if self.heartbeat_error != str(exc):
                    self._logger.warning("R1 bridge heartbeat failed: %s", exc)
                self.heartbeat_error = str(exc)
