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

"""R1 left arm + left Ruiyan hand environment.

``FrankaEnv`` is the reference for the observation format and for the
interfaces the collection scripts and ``DexHandIntervention`` use. Everything
Franka-specific is replaced:

* Reset: the robot's own joint-space reset to the ``initial`` pose (via the
  bridge and the coordinator), instead of Cartesian interpolation or a joint
  reset. ``reset_mode: hold`` leaves the arm where it is.
* Construction never moves the arm; the first ``env.reset()`` does.
* Orientation safety: the left TCP at ``initial`` is close to the XYZ-Euler
  gimbal lock (pitch ~ -84.6 deg), so the orientation is clipped as a rotation
  relative to the target pose instead of in raw Euler angles.

* Step reference: ``FrankaEnv.step`` adds the scaled delta to the *measured*
  TCP, which assumes the arm reaches each target within one step (true for the
  Franka impedance controller). The R1 target-to-FK latency is about one step
  (~100 ms), so a measured reference halves continuous motion, makes the
  displacement of an action depend on the previous action, and lets IK
  tracking errors accumulate (e.g. z drift during x/y motion). With
  ``step_reference: target`` (default) the delta is added to the previous
  *commanded* target instead, so the sum of the actions equals the net
  displacement. The target may lead the measured TCP by at most
  ``target_lead_max_position`` / ``target_lead_max_rotation`` (a stalled or
  pushed arm does not wind the target up), and the reference falls back to the
  measured TCP after a reset or a rejected target. The recorded
  ``executed_action`` is the change of the commanded target.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from rlinf.envs.realworld.common.camera import BaseCamera
from rlinf.envs.realworld.franka.tasks.dex_pnp import DexpnpConfig, DexpnpEnv

RESET_MODES = ("initial", "hold")
STEP_REFERENCES = ("target", "measured")


@dataclass
class R1DexConfig(DexpnpConfig):
    """Configuration of :class:`R1DexEnv`.

    Bridge address fields left as ``None`` are taken from the ``R1`` hardware
    config of the node. Pose vectors are ``[x, y, z, roll, pitch, yaw]`` in
    base_link; the orientation part of the safety box is a window around the
    target orientation (see :meth:`R1DexEnv._clip_position_to_safety_box`).
    """

    camera_type: Optional[str] = "r1_bridge"
    random_reset_ee_pose_region: np.ndarray = field(default_factory=lambda: np.zeros(6))
    end_effector_type: str = "ruiyan_hand"
    joint_reset_cycle: int = 1_000_000_000  # R1 has no RLinf joint reset.

    bridge_host: Optional[str] = None
    cmd_port: Optional[int] = None
    state_port: Optional[int] = None
    image_port: Optional[int] = None
    # Refuse to run against a live bridge (tests that must never move the arm).
    require_dry_run: Optional[bool] = None

    reset_mode: str = "initial"
    reset_timeout: float = 45.0
    # After reset_mode=initial the TCP must be this close to reset_ee_pose.
    reset_position_tolerance: float = 0.02
    reset_rotation_tolerance: float = 0.1
    # FK must move less than this over settle_window before the pose check.
    reset_settle_distance: float = 0.001
    reset_settle_window: float = 0.2
    reset_settle_timeout: float = 3.0
    camera_min_side: int = 256
    # Where the per-step delta starts: the previous commanded target (default)
    # or the measured TCP (the Franka behaviour). See the module docstring.
    step_reference: str = "target"
    target_lead_max_position: float = 0.015  # m, target ahead of the FK
    target_lead_max_rotation: float = 0.1  # rad
    # After the arm reset, wait until the measured hand is this close to
    # hand_reset_state before returning (the teleop process resumes from the
    # measured hand, so returning early would freeze a half-open hand).
    hand_reset_tolerance: float = 0.05
    hand_reset_timeout: float = 3.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.reset_mode not in RESET_MODES:
            raise ValueError(f"reset_mode must be one of {RESET_MODES}")
        if self.step_reference not in STEP_REFERENCES:
            raise ValueError(f"step_reference must be one of {STEP_REFERENCES}")
        if self.target_lead_max_position <= 0 or self.target_lead_max_rotation <= 0:
            raise ValueError("target lead limits must be positive")
        if self.end_effector_type != "ruiyan_hand":
            raise ValueError("R1DexEnv supports end_effector_type=ruiyan_hand only")
        if self.enable_random_reset or np.any(self.random_reset_ee_pose_region):
            raise ValueError(
                "R1 resets with the robot's own joint-space reset to 'initial'; "
                "random reset poses are not supported"
            )
        if not np.all(self.ee_pose_limit_min[3:] <= self.target_ee_pose[3:]) or not (
            np.all(self.target_ee_pose[3:] <= self.ee_pose_limit_max[3:])
        ):
            raise ValueError("the orientation window must contain target_ee_pose")


class R1DexEnv(DexpnpEnv):
    """R1 left arm and left Ruiyan hand, driven through ``r1_rlinf_bridge``."""

    CONFIG_CLS = R1DexConfig

    @property
    def task_description(self):
        return self.config.task_description or "teleoperate the R1 left arm and hand"

    # ------------------------------------------------------------ hardware
    def _setup_hardware(self):
        from rlinf.scheduler import R1HWInfo

        from .r1_controller import R1Controller

        assert self.env_idx >= 0, "env_idx must be set for R1DexEnv."
        hw = (
            self.hardware_info.config
            if isinstance(self.hardware_info, R1HWInfo)
            else None
        )
        if hw is None and self.hardware_info is not None:
            raise TypeError(
                f"hardware_info must be R1HWInfo, got {type(self.hardware_info)}"
            )
        for name, default in (
            ("bridge_host", "127.0.0.1"),
            ("cmd_port", 5590),
            ("state_port", 5591),
            ("image_port", 5592),
            ("require_dry_run", False),
        ):
            if getattr(self.config, name) is None:
                setattr(self.config, name, getattr(hw, name, default))
        if self.config.camera_serials is None and hw is not None:
            self.config.camera_serials = hw.camera_serials

        controller_node_rank = getattr(hw, "controller_node_rank", None)
        if controller_node_rank is None:
            controller_node_rank = self.node_rank
        self._controller = R1Controller.launch_controller(
            bridge_host=self.config.bridge_host,
            cmd_port=self.config.cmd_port,
            state_port=self.config.state_port,
            step_frequency=self.config.step_frequency,
            require_dry_run=self.config.require_dry_run,
            env_idx=self.env_idx,
            node_rank=controller_node_rank,
            worker_rank=self.env_worker_rank,
        )

    def _open_cameras(self):
        from .r1_camera import R1BridgeCamera

        self._cameras: list[BaseCamera] = []
        endpoint = f"tcp://{self.config.bridge_host}:{self.config.image_port}"
        for info in self._camera_infos:
            if info.camera_type != "r1_bridge":
                raise ValueError(
                    f"R1DexEnv only supports r1_bridge cameras, got {info}"
                )
            camera = R1BridgeCamera(
                info, endpoint, min_side=self.config.camera_min_side
            )
            camera.open()
            self._cameras.append(camera)

    # --------------------------------------------------------------- motion
    def _interpolate_move(self, pose: np.ndarray, timeout: float = 1.5):
        """Never interpolate: construction must not move the arm (see reset)."""
        self._logger.info(
            "R1DexEnv: skip the Franka start-up move; env.reset() resets."
        )

    def step(self, action: np.ndarray):
        """``FrankaEnv.step`` with the delta added to the step reference.

        ``FrankaEnv.step`` reads the start pose (and recomputes the executed
        action) from ``self._franka_state.tcp_pose``, and replaces
        ``self._franka_state`` with the measured state at the end of the step.
        For ``step_reference: target`` the state seen during the step carries
        the reference pose instead of the measured one.
        """
        if self.config.is_dummy or self.config.step_reference == "measured":
            return super().step(action)
        measured = self._franka_state
        reference = copy.copy(measured)
        reference.tcp_pose = self._step_reference(np.asarray(measured.tcp_pose))
        self._franka_state = reference
        try:
            return super().step(action)
        except BaseException:
            if self._franka_state is reference:
                self._franka_state = measured
            raise

    def _step_reference(self, measured: np.ndarray) -> np.ndarray:
        """Previous commanded target, at most the lead limits ahead of ``measured``."""
        target = getattr(self, "_last_target", None)
        if target is None:
            return measured.copy()
        reference = target.copy()
        lead = reference[:3] - measured[:3]
        distance = float(np.linalg.norm(lead))
        if distance > self.config.target_lead_max_position:
            reference[:3] = (
                measured[:3] + lead * self.config.target_lead_max_position / distance
            )
        measured_rotation = R.from_quat(measured[3:])
        rotation_lead = (
            R.from_quat(reference[3:]) * measured_rotation.inv()
        ).as_rotvec()
        angle = float(np.linalg.norm(rotation_lead))
        if angle > self.config.target_lead_max_rotation:
            rotation_lead *= self.config.target_lead_max_rotation / angle
            reference[3:] = (R.from_rotvec(rotation_lead) * measured_rotation).as_quat()
        return reference

    def _move_action(self, position: np.ndarray):
        if self.config.is_dummy:
            print(f"Executing dummy action towards {position=}.")
            return
        accepted = self._controller.move_arm(position.astype(np.float64)).wait()[0]
        # A rejected target (route closed, reset running, jump) re-anchors the
        # next step at the measured TCP.
        self._last_target = np.array(position, dtype=np.float64) if accepted else None

    def go_to_rest(self, joint_reset=False):
        """Reset the arm (``initial`` or ``hold``) and then the hand."""
        if joint_reset:
            self._logger.warning("R1DexEnv ignores joint_reset; reset_mode covers it.")
        self._last_target = None  # the first step after a reset starts at the FK
        hand_target = np.asarray(self.config.hand_reset_state, dtype=np.float64)
        # Start opening the hand together with the arm reset.
        self._controller.reset_end_effector(hand_target).wait()
        if self.config.reset_mode == "initial":
            self._controller.reset_to_home(self.config.reset_timeout).wait()
            self._franka_state = self._wait_until_settled()
            self._check_reset_pose(self._franka_state.tcp_pose)
        else:
            self._franka_state = self._controller.get_state().wait()[0]
            self._check_in_safety_box(self._franka_state.tcp_pose)
        # Again after the arm reset: the bridge drops a held hand target while
        # the hand route is closed, which the coordinator reset may do.
        self._controller.reset_end_effector(hand_target).wait()
        self._wait_for_hand(hand_target)
        self._last_hand_command = hand_target * self.config.hand_action_scale

    def _wait_for_hand(self, target: np.ndarray) -> None:
        """Block until the measured hand reaches ``target`` (warn on timeout)."""
        deadline = time.monotonic() + self.config.hand_reset_timeout
        while True:
            measured = np.asarray(self._controller.get_hand_state().wait()[0])
            error = float(np.max(np.abs(measured - target)))
            if error <= self.config.hand_reset_tolerance:
                return
            if time.monotonic() > deadline:
                self._logger.warning(
                    "R1 hand still %.2f from hand_reset_state after %.1f s "
                    "(blocked?); teleop resumes from the measured hand",
                    error,
                    self.config.hand_reset_timeout,
                )
                return
            time.sleep(0.05)

    def _wait_until_settled(self):
        """Return the state once the TCP stops moving (or after the timeout)."""
        cfg = self.config
        history: list[tuple[float, np.ndarray]] = []
        deadline = time.monotonic() + cfg.reset_settle_timeout
        while True:
            state = self._controller.get_state().wait()[0]
            now = time.monotonic()
            history.append((now, np.asarray(state.tcp_pose[:3], dtype=float)))
            history = [h for h in history if now - h[0] <= cfg.reset_settle_window]
            spread = max(np.linalg.norm(p - history[-1][1]) for _, p in history)
            span = now - history[0][0]
            if (
                span >= cfg.reset_settle_window * 0.9
                and spread < cfg.reset_settle_distance
            ):
                return state
            if now > deadline:
                self._logger.warning(
                    "R1 TCP still moving %.1f mm after reset", spread * 1e3
                )
                return state
            time.sleep(0.02)

    def _check_reset_pose(self, tcp_pose: np.ndarray) -> None:
        position_error = float(np.linalg.norm(tcp_pose[:3] - self._reset_pose[:3]))
        rotation_error = float(
            (
                R.from_quat(tcp_pose[3:]) * R.from_quat(self._reset_pose[3:]).inv()
            ).magnitude()
        )
        if (
            position_error > self.config.reset_position_tolerance
            or rotation_error > self.config.reset_rotation_tolerance
        ):
            raise RuntimeError(
                f"R1 TCP is {position_error * 1e3:.1f} mm / {rotation_error:.3f} rad from "
                "reset_ee_pose after the reset to initial; check target_ee_pose and "
                "reset_ee_pose_offset against the robot's initial pose."
            )

    def _check_in_safety_box(self, tcp_pose: np.ndarray) -> None:
        position = np.asarray(tcp_pose[:3])
        if np.any(position < self._xyz_safe_space.low) or np.any(
            position > self._xyz_safe_space.high
        ):
            raise RuntimeError(
                f"reset_mode=hold but the R1 TCP {position.round(3)} is outside the "
                "safety box; move the arm back (F2 resets to initial) and retry."
            )

    # --------------------------------------------------------------- safety
    def _clip_position_to_safety_box(self, position: np.ndarray) -> np.ndarray:
        """Clip position to the box and orientation to a window around the target.

        The window is applied to the XYZ-Euler angles of the rotation relative
        to the target, ``R_target^-1 * R``, which stay small and continuous
        even though the target itself is near the Euler gimbal lock.
        """
        position[:3] = np.clip(
            position[:3], self._xyz_safe_space.low, self._xyz_safe_space.high
        )
        target = R.from_euler("xyz", self.config.target_ee_pose[3:])
        relative = (target.inv() * R.from_quat(position[3:])).as_euler("xyz")
        lower = self.config.ee_pose_limit_min[3:] - self.config.target_ee_pose[3:]
        upper = self.config.ee_pose_limit_max[3:] - self.config.target_ee_pose[3:]
        clipped = np.clip(relative, lower, upper)
        if not np.allclose(clipped, relative):
            position[3:] = (target * R.from_euler("xyz", clipped)).as_quat()
        return position
