# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for mixed arm standardization and bounded hand latents."""

import numpy as np
import pytest
import torch

from rlinf.models.embodiment.lamp.diffusion_math import (
    ddim_step,
    make_diffusion_schedule,
)
from rlinf.models.embodiment.lamp.il_training_utils import (
    fit_dp_core_normalization,
    resolve_hand_latent_normalization,
)


def test_limits_preserve_arm_transform_and_latent_roundtrip():
    rng = np.random.default_rng(42)
    train = rng.normal(size=(100, 8)).astype(np.float32)
    train[-1, 6:] = [10, -12]
    old_mean, old_std = fit_dp_core_normalization(train, 6, "standard")
    offset, scale = fit_dp_core_normalization(train, 6)
    np.testing.assert_array_equal(offset[:6], old_mean[:6])
    np.testing.assert_array_equal(scale[:6], old_std[:6])
    norm = (train - offset) / scale
    np.testing.assert_allclose(norm[:, 6:].min(0), -1, atol=1e-6)
    np.testing.assert_allclose(norm[:, 6:].max(0), 1, atol=1e-6)
    np.testing.assert_allclose(norm * scale + offset, train, atol=1e-6)
    validation = train[-1].copy()
    validation[6] = 20
    assert ((validation - offset) / scale)[6] > 1  # no leakage/clipping


@pytest.mark.parametrize("source", ["lamplstm", "pca", "mlp", "vq", "vq_codebook"])
def test_prior_specific_defaults_and_legacy_override(source):
    expected = "limits" if source in {"lamplstm", "pca"} else "standard"
    assert resolve_hand_latent_normalization(source) == expected
    assert resolve_hand_latent_normalization(source, "standard") == "standard"
    with pytest.raises(ValueError, match="Unknown hand latent normalization"):
        resolve_hand_latent_normalization(source, "unknown")
    if expected == "standard":
        with pytest.raises(ValueError, match="requires lamplstm or pca"):
            resolve_hand_latent_normalization(source, "limits")


def test_constant_latent_is_finite_and_reversible():
    train = np.ones((4, 8), dtype=np.float32)
    offset, scale = fit_dp_core_normalization(train, 6, "limits")
    assert np.isfinite(scale).all() and (scale > 0).all()
    np.testing.assert_array_equal((train - offset) / scale, 0)
    with pytest.raises(ValueError):
        fit_dp_core_normalization(train, 6, "unknown")


def test_ddim_final_step_applies_coordinate_specific_limits():
    schedule = make_diffusion_schedule()
    target = torch.tensor([[[-3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0]]])
    sample = target * schedule["alphas_cumprod"][0].sqrt()
    noise = torch.zeros_like(sample)
    limits = torch.tensor([2.0] * 6 + [1.0] * 2)
    actual = ddim_step(sample, noise, 0, -1, schedule, limits)
    torch.testing.assert_close(actual, target.clamp(-limits, limits))
    legacy = ddim_step(sample, noise, 0, -1, schedule)
    torch.testing.assert_close(legacy, target.clamp(-2, 2))
