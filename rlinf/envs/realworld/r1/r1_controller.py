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

"""Ray worker that drives the R1 left arm and left Ruiyan hand via the bridge.

The method names match :class:`FrankaController`, so ``FrankaEnv.step`` and the
``DexHandIntervention`` teleop process (which calls ``get_hand_state`` and
``command_end_effector`` through a Ray handle at 60 Hz) work unchanged.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from rlinf.envs.realworld.franka.franka_robot_state import FrankaRobotState
from rlinf.scheduler import Cluster, NodePlacementStrategy, Worker
from rlinf.utils.logging import get_logger

from .bridge_client import BridgeClient, BridgeError

ACTIVE_MUX_MODE = 6  # topic_mux SPACEMOUSE_TELEOP
HAND_FINGERS = ["thumb_rotation", "thumb_bend", "index", "middle", "ring", "pinky"]

# Rejections that only mean "not now" (route closed, reset running); the arm
# simply holds. Anything else is unexpected and logged as an error.
_HOLD_ERRORS = frozenset({"resetting", "arm_not_ready", "arm_not_enabled"})


def robot_up(state: dict, dry_run: bool) -> bool:
    """Whether the bridge can move the arm and hand now."""
    routes = state.get("routes") or {}
    mode_ok = dry_run or state.get("mux_mode") == ACTIVE_MUX_MODE
    return bool(
        mode_ok
        and routes.get("arm")
        and routes.get("hand")
        and state.get("fk_ok")
        and state.get("arm_ready")
        and state.get("hand_ok")
    )


def state_to_robot_state(state: dict, tcp_vel: np.ndarray) -> FrankaRobotState:
    """Map a bridge state message to the state structure ``FrankaEnv`` reads."""
    robot_state = FrankaRobotState()
    if state.get("tcp_left") is not None:
        robot_state.tcp_pose = np.asarray(state["tcp_left"], dtype=np.float64)
    robot_state.tcp_vel = np.asarray(tcp_vel, dtype=np.float64)
    wrench = state.get("wrench")
    if wrench is not None:
        robot_state.tcp_force = np.asarray(wrench[:3], dtype=np.float64)
        robot_state.tcp_torque = np.asarray(wrench[3:6], dtype=np.float64)
    if state.get("hand") is not None:
        robot_state.hand_position = np.asarray(state["hand"], dtype=np.float64)
    return robot_state


class R1Controller(Worker):
    """R1 left arm + left Ruiyan hand through ``r1_rlinf_bridge``."""

    @staticmethod
    def launch_controller(
        bridge_host: str = "127.0.0.1",
        cmd_port: int = 5590,
        state_port: int = 5591,
        step_frequency: float = 10.0,
        require_dry_run: bool = False,
        env_idx: int = 0,
        node_rank: int = 0,
        worker_rank: int = 0,
    ):
        """Launch an R1Controller on ``node_rank`` (the node running the bridge)."""
        cluster = Cluster()
        placement = NodePlacementStrategy(node_ranks=[node_rank])
        return R1Controller.create_group(
            bridge_host, cmd_port, state_port, step_frequency, require_dry_run
        ).launch(
            cluster=cluster,
            placement_strategy=placement,
            name=f"R1Controller-{worker_rank}-{env_idx}",
        )

    def __init__(
        self,
        bridge_host: str = "127.0.0.1",
        cmd_port: int = 5590,
        state_port: int = 5591,
        step_frequency: float = 10.0,
        require_dry_run: bool = False,
    ):
        super().__init__()
        self._logger = get_logger()
        self._client = BridgeClient(
            host=bridge_host,
            cmd_port=cmd_port,
            state_port=state_port,
            step_frequency=step_frequency,
        )
        self._last_reject_log = 0.0
        try:
            self._client.start()
            if require_dry_run and not self._client.dry_run:
                raise BridgeError(
                    "require_dry_run is set but r1_rlinf_bridge is live: the real "
                    "arm would move. Start the bridge with dry_run:=true."
                )
        except BaseException:
            self._client.close()
            raise
        self._logger.info(
            "R1Controller connected to r1_rlinf_bridge at %s (dry_run=%s)",
            bridge_host,
            self._client.dry_run,
        )

    # ----------------------------------------------------------- state
    def is_dry_run(self) -> bool:
        return self._client.dry_run

    def is_robot_up(self) -> bool:
        """Mode 6, arm and hand routes active, FK and hand state fresh."""
        try:
            state = self._client.latest_state()
        except BridgeError:
            return False
        return robot_up(state, self._client.dry_run)

    def get_bridge_state(self) -> dict:
        """Raw bridge state (for diagnostics and the startup script)."""
        return self._client.latest_state()

    def get_state(self) -> FrankaRobotState:
        """Current left TCP, twist, wrench and hand state; raises if stale."""
        state = self._client.latest_state()
        if state.get("tcp_left") is None:
            raise BridgeError("R1 bridge has no left FK yet")
        return state_to_robot_state(state, self._client.tcp_velocity())

    # ------------------------------------------------------------- arm
    def move_arm(self, position: np.ndarray) -> bool:
        """Send a left TCP target ``[x, y, z, qx, qy, qz, qw]`` in base_link."""
        reply = self._client.arm_target(position)
        if reply.get("ok"):
            return True
        error = reply.get("error")
        now = time.monotonic()
        if now - self._last_reject_log > 1.0:
            log = self._logger.warning if error in _HOLD_ERRORS else self._logger.error
            log("R1 bridge rejected the arm target: %s", error)
            self._last_reject_log = now
        return False

    def reset_to_home(self, timeout: float = 45.0) -> dict:
        """Move both arms to ``initial`` (coordinator joint-space reset) and wait."""
        reset = self._client.reset_home(timeout=timeout)
        self._logger.info(
            "R1 reset to initial done in %.2f s", reset.get("duration_s") or -1
        )
        return reset

    def reset_joint(self, reset_pos: list[float]):
        raise NotImplementedError(
            "R1 has no RLinf joint reset; use reset_mode=initial (coordinator reset)."
        )

    def clear_errors(self) -> None:
        """No-op: the R1 motion controller has no Franka-style error recovery."""

    def reconfigure_compliance_params(self, params: dict[str, float]) -> None:
        """No-op: the R1 arm runs position IK, not impedance control."""

    def get_compliance_params(self) -> dict:
        return {}

    # ------------------------------------------------------------ hand
    def command_end_effector(self, action: np.ndarray) -> bool:
        """Send a hand target, RLinf Ruiyan order, normalized 0 (open) to 1."""
        reply = self._client.hand_target(action)
        if not reply.get("ok") and reply.get("error") != "stale_seq":
            raise BridgeError(
                f"R1 bridge rejected the hand target: {reply.get('error')}"
            )
        return bool(reply.get("ok"))

    def reset_end_effector(self, target_state: Optional[np.ndarray] = None) -> None:
        target = np.zeros(6) if target_state is None else np.asarray(target_state)
        self.command_end_effector(target)

    def get_hand_state(self) -> np.ndarray:
        state = self._client.latest_state()
        if state.get("hand") is None or not state.get("hand_ok"):
            raise BridgeError("R1 bridge has no fresh hand state")
        return np.asarray(state["hand"], dtype=np.float64)

    def get_hand_type(self) -> str:
        return "ruiyan_hand"

    def get_hand_detailed_state(self) -> dict:
        state = self._client.latest_state()
        return {"hand": state.get("hand"), "hand_command": state.get("hand_command")}

    def get_hand_finger_names(self) -> list[str]:
        return list(HAND_FINGERS)

    def pause_hand_evaluation(self) -> None:
        """No-op (Wuji only)."""

    def resume_hand_evaluation(self) -> None:
        """No-op (Wuji only)."""

    def clear_hand_trajectory(self) -> None:
        """No-op: the Ruiyan hand holds its last target."""

    def shutdown(self) -> None:
        """End the bridge session; the bridge stops all outputs and the arm holds."""
        self._client.close()
