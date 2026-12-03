# Continuum manipulation search profile

The baseline factory (`common.codesign_adapter.make_baseline_vec`) provides a
finite search interface for all `ContinuumManipulation-*` tasks. CMA-ES,
PPO+NGOpt, and the other trainers using this factory share the same profile.
Install Co-design Gym with the continuum extra and the non-strict decoding change
(PR #5, commit `1cd2da5` or a later revision containing it).

The core environment retains its original defaults. The baseline constructs a
copy of its configuration with the experiment's length, section, and modulus
limits. All fixed-base and Franka-mounted runs use the same design ranges.

| Setting | Baseline value |
| --- | --- |
| Total backbone reference length | At most 1.0 m |
| Individual soft or rigid segment | May occupy the whole 1.0 m budget |
| Active transverse half-dimensions | 3–30 mm, checked on both axes |
| Section aspect ratio | 1/3–3; circular sections use 1 |
| Soft Young's modulus | 0.1–50 MPa (lower bound inherited from environment config) |
| Density | Positive, at most 8,000 kg/m³, including rigid inserts |
| Axial/bending damping time | 0–0.1 s |
| Passive joint stiffness | 0–1 N m/rad |
| Passive joint damping | 0–0.1 N m s/rad |
| Rest twist and curvature | ±20 /m |
| Rest axial stretch / transverse shear | 0–1.5 / ±0.5 |
| Tendon forces | 0–500 N per tendon |

The padded search box includes zero-valued unused fields. Active dimensions
still need to be positive. The native validator checks total length, active
material properties, boundaries, routes, and other coupled conditions. A finite
search box does not make every proposed design feasible.

## Normalized routing

The search dictionary has `tendon_route_start_normalized` and
`tendon_route_end_normalized`, each with coordinates in [-1, 1]. The codec maps
these coordinates using each candidate's endpoint section dimensions:

- Rectangles use the two coordinates along their respective half-dimensions.
- Circles and ellipses use a radial square-to-disk map, followed by scaling along
  the two section axes. All square corners map inside the section.
- A relative margin of `1e-5` keeps the endpoints strictly inside the section.
- Start and end refer to the first and last traversed segments in compact active
  order, including sparse segment slots. Taper uses the corresponding endpoint
  radius. Circular aspect ratios are treated as one.

There is no independent route limit in metres. The same search vector adapts its
route offsets when section dimensions change. Endpoints can move independently.
A route crossing a narrower intermediate section may still be rejected by the
native validator, as may invalid tendon boundaries or crossings of passive hinges.
Inactive tendon routes are zeroed. `design_codec.encode(native_design)` provides
the inverse mapping for physical initial designs; it reports endpoints inside
the core section but outside the configured baseline margin instead of moving them.

Search vectors are a distinct representation. Decode them with
`env.design_codec.decode(vector)` before sending them to the native environment
or exporting physical designs. Do not interpret normalized route coordinates as
metres. The coordinate format version and resolved profile are returned in reset
info under `continuum_search`; save that object with experiment results.

## Actions and damping

The baseline action space is [-1, 1]. Tendon commands map linearly to [0, 500] N;
-1 means zero tension, 0 means 250 N, and +1 means 500 N. Arm commands retain their
native [-1, 1] scale. Custom `max_tension` values change the force mapping.

The search coordinate `soft_damping_time` replaces `soft_material_damping`.
For Young's modulus E and search value tau, the codec sets eta = tau E / 3.
SoRoMoX's axial and bending laws use 3 eta, so their Kelvin–Voigt loss factor at
frequency f is tan(delta) = 2 pi f tau. The 0.1 s ceiling corresponds to a loss
factor of about 0.63 at 1 Hz. It is an exploratory envelope, not a measured bound
for every printable material. Damping in rigid/unused segments is zero.

Use grade-specific measurements when fitting a physical material. A constant
Kelvin–Voigt parameter approximates a chosen frequency/strain/temperature range.
Neither uncured resin viscosity nor dielectric loss tangent is mechanical damping.

## Overrides

All trainers exposing `--env-kwargs` accept, for example:

```bash
--env-kwargs '{"continuum_search": {"max_backbone_length": 1.0, "max_modulus": 50000000.0, "max_joint_stiffness": 1.0, "max_joint_damping": 0.1, "max_tension": 500.0}}'
```

The Python factory accepts the same `continuum_search` dictionary and an optional
native `config=Config(...)`. The profile determines the geometry/material limits;
the supplied config determines capacities, scene, physics, and observation settings.
Training and evaluation must use identical profiles and coordinate conventions.

## Basis for the experiment settings

The fixed mount is at (0, 0, 0), on the tabletop. With the default scene, the
furthest placement center is (0.28, 0.22) m. The full 19 cm bunny asset has a
horizontal yaw envelope radius of approximately 0.1069 m. A conservative
mount-to-envelope estimate at a 10 cm lift is

`sqrt((hypot(0.28, 0.22) + 0.1069)^2 + (0.19 + 0.10 + 0.002)^2) = 0.548 m`.

Allowing a half-wrap adds `pi * 0.1069 = 0.336 m`, giving about 0.884 m. The 1 m
reference-length budget rounds this allowance upward. It is a task-scale design
budget, not a minimum reach or a guarantee of feasible grasping. It covers the
sampled manipulation region; it is not intended to reach every tabletop corner.
The same budget is used with Franka for comparable design searches.

A [TPU filament characterization](https://www.mdpi.com/2073-4360/13/20/3551)
reports tensile moduli from 5.5 MPa (Filaflex 70A), through 13.2, 28.6, and 39 MPa,
to 46.7 MPa (Smartfil Flex 93A). Its harder grades extend above 50 MPa. These
filament measurements motivate extending the search beyond silicone; printed
parts still require characterization for their infill, orientation, and strain.
The [Rus–Tolley soft robotics review](https://www.nature.com/articles/nature14543)
discusses softness through material and body compliance; 50 MPa is an experiment
ceiling, not a universal definition of a soft robot.

Measured mechanical damping spans broad ranges. At 1 Hz, a
[PDMS composite study](https://advanced.onlinelibrary.wiley.com/doi/10.1002/adom.202400132)
reports loss factors 0.13–0.16 for its filled silicone specimens, corresponding
to Kelvin–Voigt times of about 0.021–0.025 s. A
[printed TPU lattice study](https://www.mdpi.com/2073-4360/13/17/2986)
reports room-temperature loss factors 0.18–0.20 at 1 Hz, corresponding to
0.029–0.032 s. Those are particular materials and structures, not universal
bounds. The damping-time search includes these measured examples with room for
more dissipative candidates.
