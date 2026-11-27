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

"""BridgeClient and R1 camera against a fake r1_rlinf_bridge (no ROS, no robot)."""

import json
import threading
import time

import cv2
import numpy as np
import pytest

zmq = pytest.importorskip("zmq")

from rlinf.envs.realworld.common.camera import CameraInfo  # noqa: E402
from rlinf.envs.realworld.r1.bridge_client import (  # noqa: E402
    BridgeClient,
    BridgeError,
    BridgeStateStale,
    BridgeTimeout,
)
from rlinf.envs.realworld.r1.r1_camera import (  # noqa: E402
    R1BridgeCamera,
    choose_reduction,
)
from rlinf.envs.realworld.r1.r1_controller import (  # noqa: E402
    robot_up,
    state_to_robot_state,
)

TCP = [0.942, 0.3232, 1.0501, 0.6801, 0.0161, 0.7325, 0.0250]


class FakeBridge:
    """Minimal stand-in for r1_rlinf_bridge: cmd REP, state PUB, image PUB."""

    def __init__(self, dry_run=False):
        self.ctx = zmq.Context()
        self.rep = self.ctx.socket(zmq.REP)
        self.pub = self.ctx.socket(zmq.PUB)
        self.img = self.ctx.socket(zmq.PUB)
        self.cmd_port = self.rep.bind_to_random_port("tcp://127.0.0.1")
        self.state_port = self.pub.bind_to_random_port("tcp://127.0.0.1")
        self.image_port = self.img.bind_to_random_port("tcp://127.0.0.1")
        self.dry_run = dry_run
        self.session = None
        self.requests = []
        self.reply_delay = {}  # op -> seconds to wait before replying
        self.reset_outcome = ("done", "Arm enabled successfully")
        self.publish_state = True
        self.state = {
            "bridge_state": "idle",
            "mux_mode": 6,
            "routes": {"arm": True, "right_arm": True, "hand": True},
            "fk_ok": True,
            "tcp_left": list(TCP),
            "hand": [0.0] * 6,
            "hand_ok": True,
            "hand_command": None,
            "wrench": [1.0, 2.0, 3.0, 0.1, 0.2, 0.3],
            "arm_ready": True,
            "reset": {"state": "idle", "message": "", "seq": None},
        }
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.threads = [
            threading.Thread(target=self._serve, daemon=True),
            threading.Thread(target=self._publish, daemon=True),
        ]
        for thread in self.threads:
            thread.start()

    def _serve(self):
        while not self.stop.is_set():
            if not self.rep.poll(20):
                continue
            req = json.loads(self.rep.recv())
            self.requests.append(req)
            time.sleep(self.reply_delay.get(req["op"], 0.0))
            self.rep.send(json.dumps(self._handle(req)).encode())

    def _handle(self, req):
        op = req["op"]
        if op == "hello":
            self.session = req["session"]
            return {"ok": True, "dry_run": self.dry_run, "summary": {}}
        if self.session is None:
            return {"ok": False, "error": "no_session"}
        if req["session"] != self.session:
            return {"ok": False, "error": "stale_session"}
        if op == "reset_home":
            with self.lock:
                self.state["reset"] = {
                    "state": "running",
                    "message": "",
                    "seq": req["seq"],
                }
            threading.Timer(0.15, self._finish_reset, args=(req["seq"],)).start()
            return {"ok": True, "accepted": True}
        if op == "bye":
            self.session = None
        return {"ok": True}

    def _finish_reset(self, seq):
        with self.lock:
            state, message = self.reset_outcome
            self.state["reset"] = {"state": state, "message": message, "seq": seq}

    def _publish(self):
        while not self.stop.wait(0.01):
            if self.publish_state:
                with self.lock:
                    state = dict(self.state, t_mono_ns=time.monotonic_ns())
                self.pub.send(json.dumps(state).encode())

    def send_image(self, name, frame, seq=1):
        ok, jpeg = cv2.imencode(".jpg", frame)
        assert ok
        header = json.dumps({"seq": seq, "stamp": time.time(), "format": "jpeg"})
        self.img.send_multipart([name.encode(), header.encode(), jpeg.tobytes()])

    def ops(self, op):
        return [r for r in self.requests if r["op"] == op]

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=1)
        self.ctx.destroy(linger=0)


@pytest.fixture
def bridge():
    fake = FakeBridge()
    yield fake
    fake.close()


@pytest.fixture
def client(bridge):
    c = BridgeClient(
        cmd_port=bridge.cmd_port, state_port=bridge.state_port, step_frequency=10.0
    )
    c.start()
    yield c
    c.close()


def test_start_says_hello_with_step_frequency(bridge, client):
    hello = bridge.ops("hello")
    assert len(hello) == 1
    assert hello[0]["step_frequency"] == 10.0
    assert bridge.session == client.session
    assert client.dry_run is False


def test_arm_and_hand_targets_carry_increasing_seq(bridge, client):
    assert client.arm_target(TCP)["ok"]
    assert client.arm_target(TCP)["ok"]
    assert [r["seq"] for r in bridge.ops("arm_target")] == [1, 2]
    client.hand_target([1.5, -0.2, 0.3, 0.4, 0.5, 0.6])
    sent = bridge.ops("hand_target")[0]
    assert sent["seq"] == 1
    assert sent["q"] == [1.0, 0.0, 0.3, 0.4, 0.5, 0.6]  # clipped to [0, 1]


@pytest.mark.parametrize("bad", [[0.0] * 6, [np.nan] * 7])
def test_invalid_arm_target_is_not_sent(bridge, client, bad):
    with pytest.raises(ValueError):
        client.arm_target(bad)
    assert not bridge.ops("arm_target")


def test_heartbeat_keeps_the_session_alive(bridge, client):
    time.sleep(0.5)
    # One heartbeat per ~0.1 s idle period, well inside the bridge's 0.3 s watchdog.
    assert 3 <= len(bridge.ops("heartbeat")) <= 8


def test_lost_session_is_reopened_once(bridge, client):
    bridge.session = None  # bridge restarted / watchdog fired
    reply = client.arm_target(TCP)
    assert reply["ok"]
    assert len(bridge.ops("hello")) == 2


def test_timeout_raises_and_the_client_recovers(bridge, client):
    bridge.reply_delay["arm_target"] = 0.4
    with pytest.raises(BridgeTimeout):
        client.arm_target(TCP)
    bridge.reply_delay.clear()
    time.sleep(0.5)  # the fake finishes the delayed reply
    assert client.arm_target(TCP)["ok"]


def test_state_staleness_is_detected(bridge, client):
    assert client.latest_state()["mux_mode"] == 6
    bridge.publish_state = False
    time.sleep(0.6)
    with pytest.raises(BridgeStateStale):
        client.latest_state()


def test_reset_home_waits_for_done(bridge, client):
    reset = client.reset_home(timeout=2.0)
    assert reset["state"] == "done" and reset["seq"] == 1


def test_reset_home_failure_and_timeout(bridge, client):
    bridge.reset_outcome = ("failed", "tracking error")
    with pytest.raises(BridgeError, match="tracking error"):
        client.reset_home(timeout=2.0)
    bridge.reset_outcome = ("running", "")
    with pytest.raises(BridgeError, match="did not finish"):
        client.reset_home(timeout=0.4)


def test_close_says_bye(bridge):
    c = BridgeClient(cmd_port=bridge.cmd_port, state_port=bridge.state_port)
    c.start()
    c.close()
    c.close()  # idempotent
    assert len(bridge.ops("bye")) == 1


def test_no_bridge_fails_fast():
    c = BridgeClient(cmd_port=1, state_port=2)
    with pytest.raises(BridgeStateStale):
        c.start(wait_state=0.2)
    c.close()


def test_robot_up_and_state_mapping(bridge, client):
    state = client.latest_state()
    assert robot_up(state, dry_run=False)
    assert not robot_up(dict(state, mux_mode=0), dry_run=False)
    assert robot_up(dict(state, mux_mode=0), dry_run=True)
    assert not robot_up(dict(state, routes={"arm": True, "hand": False}), dry_run=False)
    assert not robot_up(dict(state, arm_ready=False), dry_run=False)
    robot_state = state_to_robot_state(state, np.arange(6.0))
    np.testing.assert_allclose(robot_state.tcp_pose, TCP)
    np.testing.assert_allclose(robot_state.tcp_force, [1, 2, 3])
    np.testing.assert_allclose(robot_state.tcp_torque, [0.1, 0.2, 0.3])
    np.testing.assert_allclose(robot_state.tcp_vel, np.arange(6.0))
    np.testing.assert_allclose(robot_state.hand_position, np.zeros(6))


def test_tcp_velocity_from_moving_fk(bridge, client):
    for k in range(30):
        with bridge.lock:
            bridge.state["tcp_left"] = [TCP[0] + 0.0005 * k] + TCP[1:]
        time.sleep(0.01)
    vel = client.tcp_velocity()
    assert 0.02 < vel[0] < 0.08  # ~5 cm/s along x
    assert abs(vel[1]) < 0.01 and abs(vel[2]) < 0.01


@pytest.mark.parametrize(
    "shape,expected",
    [((1056, 1280), 4), ((480, 640), 1), ((2160, 3840), 8), ((100, 100), 1)],
)
def test_choose_reduction(shape, expected):
    assert choose_reduction(*shape, min_side=256) == expected


def test_camera_decodes_only_its_stream_at_reduced_size(bridge):
    info = CameraInfo(
        name="wrist_1", serial_number="hand", camera_type="r1_bridge", fps=30
    )
    camera = R1BridgeCamera(info, f"tcp://127.0.0.1:{bridge.image_port}")
    camera.open()
    try:
        time.sleep(0.2)  # let the subscription reach the publisher
        wrist = np.full((1056, 1280, 3), (10, 120, 240), np.uint8)
        other = np.zeros((480, 640, 3), np.uint8)
        for seq in range(1, 4):
            bridge.send_image("hand_left", other, seq)  # prefix match, wrong name
            bridge.send_image("hand", wrist, seq)
            time.sleep(0.05)
        frame = camera.get_frame(timeout=2)
        assert frame.shape == (264, 320, 3)
        assert np.abs(frame.mean(axis=(0, 1)) - (10, 120, 240)).max() < 6
        assert camera.last_header["seq"] >= 1
    finally:
        camera.close()
