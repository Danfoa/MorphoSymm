"""Kinetic-energy invariance checks for robot symmetry profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from morpho_symm.catalogue import load_robot_spec
from morpho_symm.representations import load_robot_symmetry
from morpho_symm.validation.backends import BACKENDS, ModelNotAvailableError, ReferenceModel

__all__ = ["DEFAULT_RTOL", "KineticEnergyReport", "ModelNotAvailableError", "validate_kinetic_energy_invariance"]


@dataclass(frozen=True)
class KineticEnergyReport:
    """Numerical summary of a kinetic-energy invariance run."""

    robot: str
    group: str
    backend: str
    states_checked: int
    group_elements_checked: int
    max_absolute_error: float
    max_relative_error: float
    max_mass_matrix_residual: float
    rtol: float
    atol: float
    passed: bool
    worst_case: str

    def require_pass(self) -> "KineticEnergyReport":
        """Raise with the worst-case diagnostic if the invariance check failed."""
        if not self.passed:
            raise AssertionError(
                f"Kinetic energy is not invariant for {self.robot}/{self.group} on {self.backend}: "
                f"{self.worst_case}; max abs={self.max_absolute_error:.3e}, "
                f"max rel={self.max_relative_error:.3e}, max |M(gq) - P M(q) P^T|={self.max_mass_matrix_residual:.3e} "
                f"(rtol={self.rtol:g}, atol={self.atol:g})"
            )
        return self


DEFAULT_RTOL = 5e-3
"""Relative kinetic-energy tolerance for accepting a generator into the catalogue."""


def validate_kinetic_energy_invariance(
    robot_id: str,
    group_id: str | None = None,
    *,
    generators: list[str] | None = None,
    backend: str = "simple",
    samples: int = 32,
    seed: int = 0,
    rtol: float = DEFAULT_RTOL,
    atol: float = 1e-9,
    model: Any | None = None,
) -> KineticEnergyReport:
    """Validate ``T(q,v) = 1/2 v^T M(q) v`` under every element of a (sub)group.

    ``rtol`` is the relative energy tolerance (``DEFAULT_RTOL``). Select the (sub)group with ``group_id`` or an explicit
    list of ``generators``.

    ``backend`` is ``"simple"`` (Pinocchio, URDF from robot_descriptions) or ``"mujoco"``
    (MJCF from robot_descriptions). Pass ``model`` (a ``pinocchio.Model`` or
    ``mujoco.MjModel``) for robots robot_descriptions does not ship in that format.

    Samples are drawn in canonical coordinates (seeded, deterministic). Sample 0 is the nominal pose
    (canonical zero joints, identity base) at zero velocity; sample 1 is the nominal pose with random
    velocity; the rest add random joint angles (uniform within 45% of each joint's half-range around
    its centre; +-1.5 rad for continuous joints, +-1 rad if unlimited), a random base position
    (uniform in +-0.3 m) and orientation (random axis, angle uniform in [0, pi]). Every velocity
    component (joint rates and base linear/angular velocity) is standard normal, i.e. unit standard
    deviation in rad/s or m/s; since the check is a relative energy comparison, its scale is immaterial.
    """
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(BACKENDS)}.")
    if samples < 2:
        raise ValueError("samples must be at least 2 (nominal zero- and non-zero-velocity cases).")
    robot = robot_id.lower()
    robot_spec = load_robot_spec(robot)
    if robot_spec is None:
        raise ValueError(f"No native catalogue entry for {robot!r}.")
    reps = load_robot_symmetry(robot, group=group_id, generators=generators)
    ref: ReferenceModel = BACKENDS[backend](robot_spec, model)
    group = reps["Q_js"].group

    rng = np.random.default_rng(seed)
    states = [(ref.nominal.copy(), np.zeros(ref.nv))]
    for index in range(1, samples):
        q, v = ref.nominal.copy(), np.zeros(ref.nv)
        if index >= 2:
            q = ref.set_joints(q, np.array([rng.uniform(*slot.span) for slot in ref.joints]))
            if ref.base_q is not None:
                axis = rng.normal(size=3)
                from scipy.spatial.transform import Rotation

                rotation = Rotation.from_rotvec(axis / np.linalg.norm(axis) * rng.uniform(0, np.pi)).as_matrix()
                q = ref.set_base(q, rng.uniform(-0.3, 0.3, size=3), rotation)
        v[[slot.qvel for slot in ref.joints]] = rng.normal(size=len(ref.joints))
        if ref.base_v is not None:
            v[ref.base_v : ref.base_v + 6] = rng.normal(size=6)
        states.append((q, v))

    velocity_index = [slot.qvel for slot in ref.joints]
    max_abs = max_rel = max_residual = 0.0
    worst, failures, checked = "none", 0, 0
    for sample, (q, v) in enumerate(states):
        mass = ref.mass_matrix(q)
        energy = 0.5 * v @ mass @ v
        for element in group.elements:
            q_g = ref.set_joints(q, np.asarray(reps["Q_js"](element), dtype=float) @ ref.get_joints(q))
            tangent = np.eye(ref.nv)
            tangent[np.ix_(velocity_index, velocity_index)] = np.asarray(reps["TqQ_js"](element), dtype=float)
            if ref.base_q is not None:
                r = np.asarray(reps["R3"](element), dtype=float)
                position, rotation = ref.get_base(q)
                q_g = ref.set_base(q_g, r @ position, r @ rotation @ r.T)
                b = ref.base_v
                tangent[b : b + 3, b : b + 3] = r
                tangent[b + 3 : b + 6, b + 3 : b + 6] = np.asarray(reps["R3_pseudo"](element), dtype=float)
            mass_g = ref.mass_matrix(q_g)
            energy_g = 0.5 * (tangent @ v) @ mass_g @ (tangent @ v)
            absolute = abs(energy_g - energy)
            relative = absolute / max(abs(energy), np.finfo(float).tiny)
            max_abs, max_rel = max(max_abs, absolute), max(max_rel, relative)
            max_residual = max(max_residual, float(np.abs(mass_g - tangent @ mass @ tangent.T).max()))
            checked += 1
            if not np.isclose(energy_g, energy, rtol=rtol, atol=atol):
                failures += 1
                worst = (
                    f"sample={sample}, element={element}, T={energy:.12g}, T_transformed={energy_g:.12g}, "
                    f"abs_error={absolute:.3e}, rel_error={relative:.3e}"
                )

    return KineticEnergyReport(
        robot=robot,
        group=group.name,
        backend=backend,
        states_checked=len(states),
        group_elements_checked=checked,
        max_absolute_error=max_abs,
        max_relative_error=max_rel,
        max_mass_matrix_residual=max_residual,
        rtol=rtol,
        atol=atol,
        passed=failures == 0,
        worst_case=worst,
    )
