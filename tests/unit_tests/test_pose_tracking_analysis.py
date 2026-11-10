# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Validate measured command gains, exclusions and controller comparison configs."""

import pytest
import yaml

from toolkits.realworld_check.compare_pose_tracking import fit_gain, step_metrics


def make_step(response=0.003):
    return {
        "step": 0,
        "robot_pose_trace": {
            "state_before": {"tcp_pose": [0, 0, 0, 0, 0, 0, 1]},
            "state_after": {"tcp_pose": [response, 0, 0, 0, 0, 0, 1]},
            "sent_pose": [0.01, 0, 0, 0, 0, 0, 1],
            "requested_pose": [0.01, 0, 0, 0, 0, 0, 1],
            "action_base_input": [0.2] * 12,
            "action_base_clipped": [0.2] * 12,
            "feedback_elapsed_s": 0.1,
            "step_elapsed_s": 0.2,
        },
    }


def test_gain_uses_measured_displacement_not_target_error():
    row = step_metrics(make_step())
    assert row["error_mm"] == pytest.approx(7)
    assert row["actual_move_mm"] == pytest.approx(3)
    fit = fit_gain([row] * 30)
    assert fit["gain"] == pytest.approx(0.3)
    assert fit["relative_fit_residual"] == pytest.approx(0)
    assert fit["axis_gains"]["y"] is None


@pytest.mark.parametrize("reason", ["intervention", "input", "safety", "tiny"])
def test_exclude_contaminated_steps(reason):
    step = make_step()
    trace = step["robot_pose_trace"]
    if reason == "intervention":
        step["intervene_flag"] = [True]
    elif reason == "input":
        trace["action_base_input"][0] = 2
    elif reason == "safety":
        trace["requested_pose"][0] = 0.1
    else:
        trace["sent_pose"][0] = trace["requested_pose"][0] = 1e-6
    assert not step_metrics(step)["eligible"]


def test_quaternion_sign_does_not_look_like_safety_clipping():
    step = make_step()
    step["robot_pose_trace"]["requested_pose"][6] = -1
    assert not step_metrics(step)["safety_clipped"]


def test_comparison_recipes_only_change_control_gains():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    configs = []
    for mode in ("ordinary", "precise"):
        config = yaml.safe_load(
            (
                root
                / "evaluations/realworld"
                / f"ruiyan_stamp_seal_tracking_{mode}.yaml"
            ).read_text()
        )
        assert config["env"]["eval"]["rollout_epoch"] == 5
        override = config["env"]["eval"]["override_cfg"]
        assert override["log_pose_tracking"]
        assert override["action_scale"] == [0.07, 0.5, 1.0]
        override.pop("compliance_param")
        config["runner"]["logger"].pop("experiment_name")
        configs.append(config)
    assert configs[0] == configs[1]


def test_hydra_composes_both_recipes(monkeypatch):
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("EMBODIED_PATH", str(root / "examples/embodiment"))
    configs = []
    for mode, stiffness in [("ordinary", 1000), ("precise", 3000)]:
        with initialize_config_dir(
            version_base="1.1", config_dir=str(root / "evaluations/realworld")
        ):
            cfg = compose(config_name=f"ruiyan_stamp_seal_tracking_{mode}")
        assert cfg.env.eval.rollout_epoch == 5
        assert (
            cfg.env.eval.override_cfg.compliance_param.translational_stiffness
            == stiffness
        )
        assert cfg.env.eval.override_cfg.log_pose_tracking
        assert cfg.runner.debug_actions and cfg.runner.pause_between_eval_episodes
        configs.append(cfg)
    assert configs[0].rollout.model.model_path == configs[1].rollout.model.model_path
    assert (
        configs[0].env.eval.override_cfg.target_ee_pose
        == configs[1].env.eval.override_cfg.target_ee_pose
    )


def test_analysis_cli_reads_five_episodes_and_labels_candidate(tmp_path, monkeypatch):
    import json
    import sys

    from toolkits.realworld_check.compare_pose_tracking import main

    paths = {}
    for mode, response, stiffness in [
        ("ordinary", 0.003, 1000),
        ("precise", 0.006, 3000),
    ]:
        directory = tmp_path / mode / "debug_actions"
        directory.mkdir(parents=True)
        paths[mode] = directory.parent
        for episode in range(5):
            steps = []
            for index in range(25):
                step = make_step(response)
                step["step"] = index
                step["robot_pose_trace"].update(
                    action_scale=[0.07, 0.5, 1.0],
                    configured_compliance={"translational_stiffness": stiffness},
                    actual_compliance_at_reset={"translational_stiffness": stiffness},
                    step_frequency=10,
                )
                steps.append(step)
            records = [
                {"type": "action_chunk", "steps": steps},
                {"type": "episode_end"},
            ]
            (directory / f"episode_{episode:04d}_env_000.jsonl").write_text(
                "\n".join(json.dumps(r) for r in records) + "\n"
            )
    output = tmp_path / "comparison"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            "--ordinary",
            str(paths["ordinary"]),
            "--precise",
            str(paths["precise"]),
            "--output",
            str(output),
        ],
    )
    main()
    report = json.loads((output / "summary.json").read_text())
    assert report["candidate_translation_scale_multiplier"] == pytest.approx(0.5)
    assert report["controller_gains_verified_at_reset"]
    assert "third" in report["conclusion"]
