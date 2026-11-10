# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Action unit labels must not restrict supported RealWorld robot layouts."""

from dataclasses import replace

import pytest
import torch
from omegaconf import OmegaConf

from rlinf.data.datasets.lamp.realworld import (
    measured_states,
    realworld_hand_type,
    ruiyan_robot_spec,
    wuji_robot_spec,
)
from rlinf.envs.lamp_realworld_adapter import RealWorldLampAdapter


@pytest.mark.parametrize(
    "factory,hand", [(ruiyan_robot_spec, "ruiyan_hand"), (wuji_robot_spec, "wuji_hand")]
)
@pytest.mark.parametrize("scale", [0.04, 0.07])
def test_scale_labels_supported_through_adapter(factory, hand, scale):
    spec = factory()
    spec = replace(
        spec,
        arm_action_units=(f"scaled_translation_{scale}",) * 3
        + spec.arm_action_units[3:],
    )
    assert realworld_hand_type(spec) == hand
    cfg = OmegaConf.create(
        {
            "env_type": "realworld",
            "lamp_robot_spec": spec.to_dict(),
            "override_cfg": {"end_effector_type": hand},
        }
    )
    env = type("FakeEnv", (), {"num_envs": 1})()
    adapter = RealWorldLampAdapter(
        env, cfg, OmegaConf.create({"robot_spec": spec.to_dict()})
    )
    width = spec.hand_state_dim
    arm, state = measured_states(
        {
            "states": torch.zeros(1, width + 18),
            "hand_state_normalized": torch.zeros(1, width),
        },
        adapter.robot_spec,
    )
    assert arm.shape == (1, 6)
    assert state.shape == (1, width)


def test_other_contract_mismatch_still_rejected():
    with pytest.raises(ValueError, match="Unsupported RealWorld"):
        realworld_hand_type(replace(ruiyan_robot_spec(), action_frame="wrong_frame"))
