"""Continuum baseline geometry mapping and finite experiment limits."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from envs.continuum_manipulation.config import Config, DesignSpaceConfig, SceneConfig
from envs.continuum_manipulation.embodiment import (
    base_embodiment,
    decode,
    embodiment_space,
)

from common.codesign_adapter import make_baseline_vec
from common.continuum_design import ContinuumDesignCodec, ContinuumSearchConfig


@pytest.fixture
def setup():
    limits = ContinuumSearchConfig()
    config = limits.environment_config(
        Config(design_space=DesignSpaceConfig(max_segments=5))
    )
    return config, limits, ContinuumDesignCodec(embodiment_space(config), limits)


@pytest.mark.parametrize("section,aspect", [(0, 1), (1, 2), (2, 0.5)])
def test_routes_round_trip_and_scale_with_geometry(setup, section, aspect):
    config, _limits, codec = setup
    design = base_embodiment(config)
    design["section_kind"][:3] = section
    design["section_aspect_ratio"][:3] = aspect
    design["tendon_route_start"] *= min(aspect, 1)
    design["tendon_route_end"] *= min(aspect, 1)
    saved = deepcopy(design)
    flat = codec.encode(design)
    restored = codec.decode(flat)
    for key in design:
        np.testing.assert_array_equal(design[key], saved[key])
        np.testing.assert_allclose(restored[key], design[key], rtol=2e-6, atol=1e-10)
    decode(restored, config)
    for leaf in codec.leaves:
        if leaf.path[0] in ("segment_radius_start", "segment_radius_end"):
            flat[leaf.start : leaf.stop] *= 1.2
    scaled = codec.decode(flat)
    for endpoint in ("start", "end"):
        np.testing.assert_allclose(
            scaled[f"tendon_route_{endpoint}"],
            1.2 * restored[f"tendon_route_{endpoint}"],
        )
    decode(scaled, config)


@pytest.mark.parametrize("section", [0, 1, 2])
@pytest.mark.parametrize("point", [[0, 0], [1, 1], [-1, 1], [1, 0], [0.3, -0.8]])
def test_square_coordinates_cover_section_interior(setup, section, point):
    config, _limits, codec = setup
    design = base_embodiment(config)
    design["section_kind"][:3] = section
    design["section_aspect_ratio"][:3] = 1 if section == 0 else 2
    flat = codec.encode(design)
    for leaf in codec.leaves:
        if leaf.path[0].startswith("tendon_route_"):
            flat[leaf.start : leaf.stop] = np.tile(
                point, config.design_space.tendon_capacity
            )
    physical = codec.decode(flat)
    decoded = decode(physical, config)
    for tendon in decoded.design.tendons:
        segment = decoded.design.segments[tendon.start]
        assert segment.contains(tendon.offset, segment.radius_start)
        assert segment.contains(tendon.end_offset, segment.radius_end)
    # Encoding and decoding also works at the optimizer's box boundaries.
    np.testing.assert_allclose(
        codec.decode(codec.encode(physical))["tendon_route_start"],
        physical["tendon_route_start"],
        atol=1e-10,
    )


def test_sparse_slots_use_compact_tendon_boundaries(setup):
    config, _limits, codec = setup
    design = base_embodiment(config)
    from envs.continuum_manipulation.embodiment import SEGMENT_FIELDS

    for key in SEGMENT_FIELDS:
        design[key][[0, 2, 4]] = design[key][:3].copy()
        design[key][[1, 3]] = 0
    restored = codec.decode(codec.encode(design))
    assert decode(restored, config).slots == (0, 2, 4)
    np.testing.assert_allclose(
        restored["tendon_route_start"], design["tendon_route_start"], atol=1e-9
    )


def test_intermediate_narrow_section_and_invalid_boundaries_still_reject(setup):
    config, _limits, codec = setup
    design = base_embodiment(config)
    design["tendon_end_boundary"][0] = 3
    flat = codec.encode(design)
    for leaf in codec.leaves:
        if leaf.path[0] in ("segment_radius_start", "segment_radius_end"):
            flat[leaf.start + 1] = 0.003
    with pytest.raises(ValueError, match="route leaves"):
        decode(codec.decode(flat), config)
    for leaf in codec.leaves:
        if leaf.path[0] == "tendon_end_boundary":
            flat[leaf.start] = 5
    with pytest.raises(ValueError, match="tendon boundary"):
        decode(codec.decode(flat), config)


def test_finite_bounds_and_material_timescale(setup):
    config, _limits, codec = setup
    assert np.isfinite(codec.low).all() and np.isfinite(codec.high).all()
    assert Config().design_space.max_length is None
    assert Config().design_space.max_modulus == 5e6
    assert config.design_space.max_modulus == 50e6
    design = base_embodiment(config, num_segments=1)
    design["segment_length"][0] = 0.9
    flat = codec.encode(design)
    for leaf in codec.leaves:
        if leaf.path[0] == "soft_young_modulus":
            flat[leaf.start] = 50e6
        if leaf.path[0] == "soft_damping_time":
            flat[leaf.start] = 0.03
    restored = codec.decode(flat)
    assert restored["soft_material_damping"][0] == pytest.approx(500000)
    decode(restored, config)
    restored["segment_length"][0] = 1.01
    with pytest.raises(ValueError):
        decode(restored, config)


def test_adapter_factory_uses_profile_and_maps_full_force_range():
    config = Config(design_space=DesignSpaceConfig(max_segments=2, tendon_capacity=4))
    env, base = make_baseline_vec(
        "ContinuumManipulation-LiftFixedState", 2, device="cpu", config=config
    )
    try:
        assert np.isfinite(env.embodiment_space.low).all()
        assert np.isfinite(env.embodiment_space.high).all()
        assert env.env.config.design_space.max_modulus == 50e6
        assert config.design_space.max_modulus == 5e6
        assert env.validate_embodiment(np.stack([base, base])).all()
        actions = torch.ones((2, env.single_action_space.shape[0]))
        actions[0] = -1
        physical = env._decode_actions(actions)
        np.testing.assert_array_equal(physical[:, :4], [[0] * 4, [500] * 4])
        np.testing.assert_array_equal(physical[:, 4:], [[-1] * 7, [1] * 7])
    finally:
        env.close()


def test_gpu_reset_and_step():
    import os

    if os.environ.get("CONTINUUM_TEST_DEVICE") != "cuda:0":
        pytest.skip("set CONTINUUM_TEST_DEVICE=cuda:0 for the GPU integration check")
    config = Config(
        design_space=DesignSpaceConfig(max_segments=1, tendon_capacity=4),
        scene=SceneConfig(
            object_kind="cylinder",
            object_mass=0.05,
            object_shell_thickness=None,
            settle_time=0,
        ),
    )
    env, base = make_baseline_vec(
        "ContinuumManipulation-LiftFixedState", 2, device="cuda:0", config=config
    )
    try:
        obs, rejected, info = env.reset(seed=1, embodiment=np.stack([base, base]))
        assert info["continuum_search"]["max_backbone_length"] == 1.0
        assert info["continuum_search"]["max_tension"] == 500.0
        assert not rejected.any() and torch.isfinite(obs).all()
        actions = torch.full(
            (2, env.single_action_space.shape[0]), -1.0, device="cuda:0"
        )
        obs, reward, _, _, _ = env.step(actions)
        assert torch.isfinite(obs).all() and torch.isfinite(reward).all()
    finally:
        env.close()


def test_mount_choice_preserves_search_limits():
    from dataclasses import replace

    from envs.continuum_manipulation.config import RobotSetupConfig

    profile = ContinuumSearchConfig()
    fixed = profile.environment_config(Config())
    mounted = profile.environment_config(
        replace(Config(), robot=RobotSetupConfig(arm_enabled=True))
    )
    assert fixed.design_space == mounted.design_space
    assert mounted.design_space.max_length == 1.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_tension": -1},
        {"max_damping_time": np.inf},
        {"route_margin": 1},
        {"max_radius": 0.001},
    ],
)
def test_invalid_profile_is_rejected(kwargs):
    with pytest.raises(ValueError):
        ContinuumSearchConfig(**kwargs)
