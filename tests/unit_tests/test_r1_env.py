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

"""R1DexEnv with a fake controller: config, reset modes, orientation clipping."""

import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation as R

from rlinf.envs.realworld.r1 import R1DexConfig, R1DexEnv
from rlinf.scheduler.hardware import NodeHardwareConfig
from rlinf.scheduler.hardware.robots.r1 import R1Config, R1Robot

REPO = Path(__file__).resolve().parents[2]
ENV_YAML = REPO / "examples/embodiment/config/env/realworld_r1_dex.yaml"
HAND_YAML = REPO / "examples/embodiment/config/env/dexhand/r1_ruiyan_left.yaml"


def override_cfg(**extra):
    """Task defaults from the YAML plus the R1 hand/camera overrides."""
    cfg = dict(yaml.safe_load(ENV_YAML.read_text())["override_cfg"])
    hand = yaml.safe_load(HAND_YAML.read_text())["env"]["eval"]["override_cfg"]
    cfg.update(hand)
    cfg.update(extra)
    return cfg


def make_env(**extra):
    """A dummy env (no hardware) whose controller is then replaced by a fake."""
    env = R1DexEnv(override_cfg(is_dummy=True, **extra), None, None, 0)
    env._controller = Mock()
    env._reset_pose = np.concatenate(
        [
            env.config.reset_ee_pose[:3],
            R.from_euler("xyz", env.config.reset_ee_pose[3:]).as_quat(),
        ]
    )
    return env


def fake_state(env, tcp_pose, hand=None):
    state = SimpleNamespace(tcp_pose=np.asarray(tcp_pose, dtype=float))
    env._controller.get_state.return_value.wait.return_value = [state]
    hand = np.zeros(6) if hand is None else np.asarray(hand, dtype=float)
    env._controller.get_hand_state.return_value.wait.return_value = [hand]
    return state


def test_yaml_defaults_build_a_valid_config():
    cfg = R1DexConfig(**override_cfg())
    np.testing.assert_allclose(cfg.reset_ee_pose, cfg.target_ee_pose)
    np.testing.assert_allclose(cfg.ee_pose_limit_min[2], 1.0001)  # initial z - 5 cm
    np.testing.assert_allclose(cfg.ee_pose_limit_max[2], 1.3001)  # initial z + 25 cm
    assert cfg.reset_mode == "initial"
    assert cfg.camera_type == "r1_bridge"
    np.testing.assert_array_equal(cfg.random_reset_ee_pose_region, np.zeros(6))


def test_target_quaternion_matches_the_measured_initial_tcp():
    cfg = R1DexConfig(**override_cfg())
    measured = np.array([0.6801, 0.0161, 0.7325, 0.0250])
    quat = R.from_euler("xyz", cfg.target_ee_pose[3:]).as_quat()
    assert abs(abs(np.dot(quat, measured / np.linalg.norm(measured))) - 1) < 1e-6


@pytest.mark.parametrize(
    "bad",
    [
        {"reset_mode": "joint"},
        {"random_reset_ee_pose_region": [0.05, 0, 0, 0, 0, 0]},
        {"enable_random_reset": True},
        {"end_effector_type": "franka_gripper"},
        {"ee_pose_limit_min_offset": [-0.2, -0.2, -0.05, 0.1, -0.3, -0.3]},
    ],
)
def test_invalid_configs_are_rejected(bad):
    with pytest.raises(ValueError):
        R1DexConfig(**override_cfg(**bad))


def test_dummy_env_spaces_match_the_ruiyan_layout():
    env = make_env()
    assert env.action_space.shape == (12,)
    state = env.observation_space["state"]
    assert state["tcp_pose"].shape == (7,)
    assert state["hand_position"].shape == (6,)
    assert set(env.observation_space["frames"].spaces) == {"wrist_1", "global"}
    assert env.observation_space["frames"]["wrist_1"].shape == (128, 128, 3)


def test_construction_helpers_never_move_the_arm():
    env = make_env()
    env._interpolate_move(env._reset_pose)
    assert env._controller.method_calls == []


def test_reset_initial_runs_the_robot_reset_then_opens_the_hand():
    env = make_env(reset_settle_window=0.03, reset_settle_timeout=0.5)
    fake_state(env, env._reset_pose + np.r_[0.003, 0, 0, 0, 0, 0, 0])
    env.go_to_rest()
    env._controller.reset_to_home.assert_called_once_with(45.0)
    # Opened with the arm reset and again after it (routes re-opened).
    assert env._controller.reset_end_effector.call_count == 2
    for call in env._controller.reset_end_effector.call_args_list:
        np.testing.assert_array_equal(call.args[0], np.zeros(6))
    env._controller.get_hand_state.assert_called()
    np.testing.assert_array_equal(env._last_hand_command, np.zeros(6))


def test_reset_waits_until_the_hand_is_open():
    """The teleop process resumes from the measured hand, so reset must wait."""
    env = make_env(reset_settle_window=0.03, reset_settle_timeout=0.5)
    fake_state(env, env._reset_pose)
    readings = iter([np.full(6, 0.9), np.full(6, 0.4), np.full(6, 0.03)])
    env._controller.get_hand_state.return_value.wait.side_effect = lambda: [
        next(readings)
    ]
    env.go_to_rest()
    assert env._controller.get_hand_state.call_count == 3


def test_reset_gives_up_on_a_blocked_hand_after_the_timeout():
    env = make_env(
        reset_settle_window=0.03, reset_settle_timeout=0.5, hand_reset_timeout=0.2
    )
    fake_state(env, env._reset_pose, hand=np.full(6, 0.5))
    started = time.monotonic()
    env.go_to_rest()  # warns, does not raise
    assert 0.2 <= time.monotonic() - started < 1.0


def test_reset_initial_rejects_a_wrong_final_pose():
    env = make_env(reset_settle_window=0.03, reset_settle_timeout=0.5)
    fake_state(env, env._reset_pose + np.r_[0.05, 0, 0, 0, 0, 0, 0])
    with pytest.raises(RuntimeError, match="from reset_ee_pose"):
        env.go_to_rest()
    env._controller.reset_end_effector.assert_called_once()  # only the early open


def test_reset_hold_never_moves_the_arm():
    env = make_env(reset_mode="hold")
    fake_state(env, env._reset_pose + np.r_[0.1, 0.1, 0, 0, 0, 0, 0])
    env.go_to_rest()
    env._controller.reset_to_home.assert_not_called()
    env._controller.move_arm.assert_not_called()
    assert env._controller.reset_end_effector.call_count == 2


def test_reset_hold_refuses_outside_the_safety_box():
    env = make_env(reset_mode="hold")
    fake_state(env, env._reset_pose + np.r_[0, 0, -0.1, 0, 0, 0, 0])  # below z limit
    with pytest.raises(RuntimeError, match="outside the safety box"):
        env.go_to_rest()


def test_position_clip_enforces_the_z_window():
    env = make_env()
    pose = env._reset_pose.copy()
    pose[2] = 0.9
    assert env._clip_position_to_safety_box(pose)[2] == pytest.approx(1.0001)
    pose[2] = 1.5
    assert env._clip_position_to_safety_box(pose)[2] == pytest.approx(1.3001)


def test_orientation_inside_the_window_is_untouched():
    env = make_env()
    target = R.from_quat(env._reset_pose[3:])
    pose = env._reset_pose.copy()
    pose[3:] = (target * R.from_rotvec([0.1, -0.1, 0.05])).as_quat()
    clipped = env._clip_position_to_safety_box(pose.copy())
    np.testing.assert_allclose(clipped[3:], pose[3:])


@pytest.mark.parametrize("axis", [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.6, 0.8, 0]])
def test_orientation_clip_is_bounded_and_continuous_near_gimbal_lock(axis):
    """Sweep a base-frame rotation through the window edge: no jumps, bounded."""
    env = make_env()
    target = R.from_quat(env._reset_pose[3:])
    previous = None
    for angle in np.linspace(-0.8, 0.8, 321):
        pose = env._reset_pose.copy()
        pose[3:] = (R.from_rotvec(np.asarray(axis) * angle) * target).as_quat()
        out = R.from_quat(env._clip_position_to_safety_box(pose)[3:])
        relative = (target.inv() * out).as_euler("xyz")
        assert np.all(np.abs(relative) <= 0.3 + 1e-9)
        if previous is not None:
            assert (previous.inv() * out).magnitude() < 0.02  # step is 0.005 rad
        previous = out


class FakeArm:
    """Controller stand-in: records targets; the measured TCP is set by the test."""

    def __init__(self, env, measured):
        self.env, self.sent, self.accept = env, [], True
        self.set_measured(measured)
        ctrl = env._controller
        ctrl.move_arm.side_effect = self._move
        ctrl.get_state.return_value.wait.side_effect = lambda: [self._state()]
        ctrl.get_hand_state.return_value.wait.return_value = [np.zeros(6)]

    def set_measured(self, pose):
        self.measured = np.asarray(pose, dtype=float).copy()

    def _state(self):
        return SimpleNamespace(tcp_pose=self.measured.copy())

    def _move(self, position):
        self.sent.append(np.asarray(position, dtype=float).copy())
        return Mock(wait=Mock(return_value=[self.accept]))


def make_stepping_env(**extra):
    """A non-dummy step path with the fake arm; no cameras, no reward."""
    env = make_env(step_frequency=1000.0, **extra)
    env.config.is_dummy = False
    env._get_observation = lambda: {}
    env._calc_step_reward = lambda obs, effective: 0.0
    arm = FakeArm(env, env._reset_pose)
    env._franka_state = arm._state()
    env._last_target = None
    return env, arm


def x_action(value):
    action = np.zeros(12)
    action[0] = value
    return action


def test_target_reference_accumulates_on_the_commanded_target():
    """A lagging arm: deltas add to the previous target, not the stale FK."""
    env, arm = make_stepping_env()
    x0 = env._reset_pose[0]
    for _ in range(3):
        _, _, _, _, info = env.step(x_action(0.5))  # 2.5 mm per step
        assert info["executed_action"][0] == pytest.approx(0.5)
    sent_x = [pose[0] - x0 for pose in arm.sent]
    np.testing.assert_allclose(sent_x, [0.0025, 0.005, 0.0075], atol=1e-12)


def test_measured_reference_keeps_the_franka_behaviour():
    env, arm = make_stepping_env(step_reference="measured")
    for _ in range(3):
        env.step(x_action(0.5))
    sent_x = [pose[0] - env._reset_pose[0] for pose in arm.sent]
    np.testing.assert_allclose(sent_x, [0.0025] * 3, atol=1e-12)


def test_zero_actions_hold_the_target_while_the_fk_lags():
    env, arm = make_stepping_env()
    env.step(x_action(1.0))
    arm.set_measured(env._reset_pose + np.r_[0.001, 0, -0.0005, 0, 0, 0, 0])
    for _ in range(5):
        _, _, _, _, info = env.step(np.zeros(12))
        assert np.allclose(info["executed_action"][:6], 0.0, atol=1e-9)
    np.testing.assert_allclose(arm.sent[-1], arm.sent[0], atol=1e-12)  # no z creep


def test_target_lead_is_limited_for_a_stalled_arm():
    env, arm = make_stepping_env()
    for _ in range(20):  # 20 x 5 mm with the arm stuck at the reset pose
        _, _, _, _, info = env.step(x_action(1.0))
    lead = arm.sent[-1][:3] - env._reset_pose[:3]
    assert np.linalg.norm(lead) == pytest.approx(0.015 + 0.005)
    assert info["executed_action"][0] == pytest.approx(1.0)


def test_rotation_lead_is_limited():
    env, arm = make_stepping_env()
    action = np.zeros(12)
    action[3] = 1.0  # 0.03 rad per step about base x
    for _ in range(20):
        env.step(action)
    lead = R.from_quat(arm.sent[-1][3:]) * R.from_quat(env._reset_pose[3:]).inv()
    assert lead.magnitude() == pytest.approx(0.1 + 0.03, abs=1e-6)


def test_rejected_target_and_reset_reanchor_at_the_fk():
    env, arm = make_stepping_env()
    env.step(x_action(1.0))
    arm.accept = False
    env.step(x_action(1.0))  # rejected: the next step starts at the FK
    arm.accept = True
    env.step(x_action(1.0))
    np.testing.assert_allclose(arm.sent[-1][0] - env._reset_pose[0], 0.005)
    env.config.reset_mode = "hold"
    env._controller.reset_end_effector.return_value = Mock()
    env.go_to_rest()
    env.step(x_action(1.0))
    np.testing.assert_allclose(arm.sent[-1][0] - env._reset_pose[0], 0.005)


def test_target_reference_respects_the_z_window():
    env, arm = make_stepping_env()
    action = np.zeros(12)
    action[2] = -1.0
    for _ in range(15):  # 7.5 cm down requested, the window allows 5 cm
        arm.set_measured(arm.sent[-1] if arm.sent else env._reset_pose)
        env.step(action)
    assert arm.sent[-1][2] == pytest.approx(1.0001)


@pytest.mark.parametrize(
    "bad",
    [{"step_reference": "fk"}, {"target_lead_max_position": 0.0}],
)
def test_invalid_step_reference_configs(bad):
    with pytest.raises(ValueError):
        R1DexConfig(**override_cfg(**bad))


def test_task_is_registered():
    assert "R1DexEnv-v1" in gym.registry


def test_r1_hardware_config_and_enumeration():
    assert NodeHardwareConfig._hardware_config_registry["R1"] is R1Config
    configs = [
        R1Config(node_rank=0, camera_serials=["hand_left", "head"]),
        R1Config(node_rank=1),
    ]
    resource = R1Robot.enumerate(0, configs)
    assert len(resource.infos) == 1
    assert resource.infos[0].config.camera_serials == ["hand_left", "head"]
    assert R1Robot.enumerate(2, configs) is None
    with pytest.raises(AssertionError):
        R1Config(node_rank=0, cmd_port=70000)
