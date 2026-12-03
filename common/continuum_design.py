"""Finite continuum search coordinates owned by the baseline experiments."""

from dataclasses import asdict, dataclass, replace

import numpy as np
from gymnasium import spaces

from .codesign_adapter import FlatCodesignVecEnv, SpaceCodec


@dataclass(frozen=True)
class ContinuumSearchConfig:
    """Experiment limits; distances are metres and material units are SI.

    Damping is searched as an axial/bending retardation time, 3 eta / E.
    These settings apply only when the baseline adapter constructs an environment.
    """

    max_backbone_length: float = 1.0
    min_radius: float = 0.003
    max_radius: float = 0.03
    min_aspect_ratio: float = 1 / 3
    max_aspect_ratio: float = 3.0
    max_modulus: float = 50e6
    max_density: float = 8000.0
    max_damping_time: float = 0.1
    max_joint_stiffness: float = 1.0
    max_joint_damping: float = 0.1
    max_tension: float = 500.0
    max_rest_curvature: float = 20.0
    max_rest_shear: float = 0.5
    max_rest_stretch: float = 1.5
    route_margin: float = 1e-5

    def __post_init__(self):
        """Validate finite search limits and the strict section-interior margin.

        Returns:
            None.

        Raises:
            ValueError: A limit is negative/nonfinite, geometry has zero extent,
                lower bounds exceed upper bounds, or the route margin is invalid.
        """
        values = asdict(self)
        if any(
            isinstance(v, bool) or not np.isfinite(v) or v < 0 for v in values.values()
        ):
            raise ValueError("continuum search limits must be finite and nonnegative")
        positive = (
            "max_backbone_length",
            "min_radius",
            "max_radius",
            "min_aspect_ratio",
            "max_aspect_ratio",
            "max_modulus",
            "max_density",
            "max_rest_stretch",
            "route_margin",
        )
        if any(values[name] == 0 for name in positive):
            raise ValueError(
                "geometry, density, modulus, and route margin must be positive"
            )
        if (
            self.min_radius > self.max_radius
            or self.min_aspect_ratio > self.max_aspect_ratio
        ):
            raise ValueError("continuum search lower bounds exceed upper bounds")
        if self.route_margin >= 1:
            raise ValueError("route_margin must lie strictly between zero and one")

    def environment_config(self, config):
        """Apply experiment geometry/material limits to a copied configuration.

        Args:
            config: Core continuum Config, including scene and physics settings.

        Returns:
            A new Config with the baseline's acceptance limits. Core defaults and
            the caller's configuration are not mutated.
        """
        return replace(
            config,
            design_space=replace(
                config.design_space,
                max_length=self.max_backbone_length,
                max_soft_length=self.max_backbone_length,
                max_rigid_length=self.max_backbone_length,
                min_radius=self.min_radius,
                max_radius=self.max_radius,
                min_aspect_ratio=self.min_aspect_ratio,
                max_aspect_ratio=self.max_aspect_ratio,
                max_modulus=self.max_modulus,
            ),
        )


def _section_scale(design, tendon, endpoint):
    """Find the section at one tendon endpoint in compact segment order.

    Args:
        design: Physical embodiment dictionary, including boundary indices.
        tendon: Tendon slot index.
        endpoint: Either 'start' or 'end'.

    Returns:
        Pair of transverse half-dimensions and section tag, or None if geometry
        or boundaries are invalid. Such proposals remain subject to core validation.
    """
    slots = np.flatnonzero(design["segment_kind"])
    a = int(design["tendon_start_boundary"][tendon])
    b = int(design["tendon_end_boundary"][tendon])
    if not 0 <= a < b <= len(slots):
        return None
    slot = slots[a if endpoint == "start" else b - 1]
    section = int(design["section_kind"][slot])
    radius = design[f"segment_radius_{endpoint}"][slot]
    aspect = 1.0 if section == 0 else design["section_aspect_ratio"][slot]
    scale = np.array([radius, radius * aspect])
    if section not in (0, 1, 2) or not np.isfinite(scale).all() or np.any(scale <= 0):
        return None
    return scale, section


def _square_disk(value, inverse=False):
    """Map a square to a disk radially, with an inverse for physical designs.

    Args:
        value: Two normalized coordinates in the square or disk.
        inverse: If True, map the disk back to the square.

    Returns:
        A new two-vector. The origin maps to itself; square corners map to the
        circle, preserving direction and covering the full disk.
    """
    norm = np.linalg.norm(value)
    maximum = np.max(np.abs(value))
    if norm == 0:
        return value.copy()
    return value * (norm / maximum if inverse else maximum / norm)


class ContinuumDesignCodec(SpaceCodec):
    """Flatten finite search variables and map routes/damping to physical units."""

    def __init__(self, physical_space, limits):
        """Create a search codec for a configured continuum environment.

        Args:
            physical_space: Native Dict embodiment space.
            limits: ContinuumSearchConfig defining the experiment bounds.

        Returns:
            None.
        """
        self.limits = limits
        leaves = dict(physical_space.spaces)
        for name, high in (
            ("segment_density", limits.max_density),
            ("joint_stiffness", limits.max_joint_stiffness),
            ("joint_damping", limits.max_joint_damping),
        ):
            leaves[name] = spaces.Box(0, high, leaves[name].shape, np.float64)
        damping = leaves.pop("soft_material_damping")
        leaves["soft_damping_time"] = spaces.Box(
            0, limits.max_damping_time, damping.shape, np.float64
        )
        strain = leaves["segment_rest_strain"]
        low = np.array(
            [-limits.max_rest_curvature] * 3
            + [0, -limits.max_rest_shear, -limits.max_rest_shear]
        )
        high = np.array(
            [limits.max_rest_curvature] * 3
            + [limits.max_rest_stretch, limits.max_rest_shear, limits.max_rest_shear]
        )
        leaves["segment_rest_strain"] = spaces.Box(
            np.broadcast_to(low, strain.shape).copy(),
            np.broadcast_to(high, strain.shape).copy(),
            dtype=np.float64,
        )
        for endpoint in ("start", "end"):
            route = leaves.pop(f"tendon_route_{endpoint}")
            leaves[f"tendon_route_{endpoint}_normalized"] = spaces.Box(
                -1, 1, route.shape, np.float64
            )
        super().__init__(spaces.Dict(leaves))
        if not np.isfinite(self.low).all() or not np.isfinite(self.high).all():
            raise ValueError("continuum baseline requires finite geometry bounds")

    def encode(self, value):
        """Encode a native physical embodiment into baseline search coordinates.

        Args:
            value: Physical embodiment dictionary with tendon offsets in metres.

        Returns:
            Flat float32 search vector, with normalized routes and damping times.

        Raises:
            ValueError: An active tendon has invalid endpoint geometry or cannot
                fit within the configured routing margin.
        """
        result = {key: np.array(array, copy=True) for key, array in value.items()}
        eta = result.pop("soft_material_damping")
        modulus = result["soft_young_modulus"]
        result["soft_damping_time"] = np.divide(
            3 * eta,
            modulus,
            out=np.zeros_like(eta, dtype=float),
            where=(result["segment_kind"] == 1) & (modulus > 0),
        )
        for endpoint in ("start", "end"):
            physical = result.pop(f"tendon_route_{endpoint}")
            normalized = np.zeros_like(physical)
            for tendon in np.flatnonzero(result["tendon_active"]):
                section = _section_scale(result, tendon, endpoint)
                if section is None:
                    raise ValueError("cannot encode invalid tendon endpoint geometry")
                scale, kind = section
                point = physical[tendon] / (scale * (1 - self.limits.route_margin))
                normalized[tendon] = (
                    point if kind == 1 else _square_disk(point, inverse=True)
                )
                if np.max(np.abs(normalized[tendon])) > 1 + 1e-7:
                    raise ValueError(
                        "tendon endpoint exceeds the baseline routing margin"
                    )
            result[f"tendon_route_{endpoint}_normalized"] = normalized
        return super().encode(result)

    def _decode_one(self, value):
        """Decode one search vector, retaining physical validation downstream.

        Args:
            value: Flat finite search vector.

        Returns:
            Physical embodiment dictionary. Invalid boundaries are preserved for
            rejection by the environment; intermediate section containment is
            checked by the environment as well.
        """
        result = super()._decode_one(value)
        time = result.pop("soft_damping_time")
        result["soft_material_damping"] = np.where(
            result["segment_kind"] == 1, time * result["soft_young_modulus"] / 3, 0
        )
        for endpoint in ("start", "end"):
            normalized = result.pop(f"tendon_route_{endpoint}_normalized")
            physical = np.zeros_like(normalized)
            for tendon in np.flatnonzero(result["tendon_active"]):
                section = _section_scale(result, tendon, endpoint)
                if section is None:
                    continue
                scale, kind = section
                point = (
                    normalized[tendon]
                    if kind == 1
                    else _square_disk(normalized[tendon])
                )
                physical[tendon] = point * scale * (1 - self.limits.route_margin)
            result[f"tendon_route_{endpoint}"] = physical
        return result


class ContinuumFlatVecEnv(FlatCodesignVecEnv):
    """Baseline-only finite design box and normalized tendon-force actions."""

    def __init__(self, env, *, limits, **kwargs):
        """Wrap a continuum batch for the existing optimization scripts.

        Args:
            env: Native continuum vector environment.
            limits: Experiment search configuration.
            **kwargs: Transport settings accepted by FlatCodesignVecEnv.

        Returns:
            None.
        """
        from envs.continuum_manipulation.embodiment import base_embodiment

        self.search_config = limits
        if env.base_embodiment is None:
            env.base_embodiment = base_embodiment(env.config)
        super().__init__(
            env,
            design_codec=ContinuumDesignCodec(env.embodiment_space, limits),
            **kwargs,
        )
        self.single_action_space = spaces.Box(
            -1, 1, env.single_action_space.shape, np.float32
        )
        self.action_space = self.single_action_space

    def reset(self, *, seed=None, options=None, embodiment=None):
        """Reset the batch and expose the experiment's coordinate convention.

        Args:
            seed: Optional reset seed.
            options: Optional native reset options.
            embodiment: Flat baseline designs, or None for the base design.

        Returns:
            Observation, rejection flags, and info including the search profile
            and coordinate-format version for experiment records.
        """
        obs, rejected, info = super().reset(
            seed=seed, options=options, embodiment=embodiment
        )
        info = dict(
            info,
            continuum_search={"coordinate_version": 1, **asdict(self.search_config)},
        )
        return obs, rejected, info

    def _decode_actions(self, actions):
        """Map normalized actions to tendon forces and native arm commands.

        Args:
            actions: Tensor or array of actions in [-1, 1].

        Returns:
            CPU NumPy action array: tendon forces in [0, max_tension] N and
            arm commands in [-1, 1], matching the continuum environment API.
        """
        result = np.clip(self._numpy(actions), -1, 1).astype(np.float64, copy=True)
        count = self.env.config.design_space.tendon_capacity
        result[:, :count] = (result[:, :count] + 1) * (
            self.search_config.max_tension / 2
        )
        return result
