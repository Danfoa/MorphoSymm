"""Locate the inertial parameters that break a morphological symmetry.

When a symmetry transformation fails the kinetic-energy check, every link is compared with its image under the transformation
at the nominal (symmetric) pose, in this order:

0. joint frame:     origin_i = R origin_sigma(i)
1. mass:            m_i = m_sigma(i)
2. COM:             c_i = R c_sigma(i) relative to the joint frame, and |c_i| = |c_sigma(i)| from the reference frame
3. inertia:         I_i = m_i/m_sigma(i) R I_sigma(i) R^T (conjugation by the Euclidean transformation R, about each link's COM),
                    checked as trace -> principal moments -> products of inertia, so that a pure mass difference is
                    not reported as an inertia error
4. armature:        reflected rotor inertia of the actuated joint

``sigma`` is the branch-instance / DoF permutation of the transformation, so both instance-exchanging pairs (left leg
<-> right leg) and links mapped onto themselves (base, torso, central joints) are covered; the latter must have a
COM/joint frame on the symmetry plane and an inertia invariant under conjugation by R.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from morpho_symm.catalogue import commented_generators, load_robot_spec, load_symmetry_spec
from morpho_symm.representations import _compile_config
from morpho_symm.validation.backends import BACKENDS, LinkInertial

__all__ = ["AsymmetryFinding", "AsymmetryReport", "diagnose_inertial_asymmetry"]

MASS_RTOL = 1e-6
COM_ATOL = 1e-5  # metres
INERTIA_RTOL = 1e-4  # relative to the largest entry of the link's inertia
ARMATURE_ATOL = 1e-9


@dataclass(frozen=True)
class AsymmetryFinding:
    transformation: str
    branch: str
    link: str
    image: str  # the link it is mapped onto (equal to `link` for self-mapped links)
    check: str  # "joint frame" | "mass" | "com" | "com norm" | "inertia trace" | "inertia principal moments" | ...
    magnitude: float
    message: str


@dataclass(frozen=True)
class AsymmetryReport:
    robot: str
    backend: str
    pairs_checked: dict[str, int]  # per symmetry transformation
    findings: tuple[AsymmetryFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_transformation(self) -> dict[str, list[AsymmetryFinding]]:
        grouped: dict[str, list[AsymmetryFinding]] = defaultdict(list)
        for finding in self.findings:
            grouped[finding.transformation].append(finding)
        return grouped

    def __str__(self) -> str:
        lines = [f"Inertial asymmetry report: {self.robot} ({self.backend} model)"]
        for transformation, count in self.pairs_checked.items():
            issues = self.by_transformation().get(transformation, [])
            lines.append(f"\nSymmetry transformation `{transformation}`: {count} links checked, {len(issues)} issue(s)")
            by_branch: dict[str, list[AsymmetryFinding]] = defaultdict(list)
            for issue in issues:
                by_branch[issue.branch].append(issue)
            for branch, items in by_branch.items():
                lines.append(f"  kinematic branch '{branch}':")
                for item in items:
                    target = item.link if item.link == item.image else f"{item.link} <-> {item.image}"
                    lines.append(f"    - {target}: {item.message}")
        return "\n".join(lines)


def _generator_element(robot_spec: dict[str, Any], name: str, spec: dict[str, Any]):
    """Compile a single symmetry transformation and return (reps, group element, order of the element)."""
    rotation = spec.get("euclidean", {}).get("rotation")
    order = int(round(2 * np.pi / float(rotation["angle"]))) if rotation else 2
    reps, joints = _compile_config(robot_spec, f"C{order}", {name: spec})
    return reps, reps["Q_js"].group.generators[0], order


AXES = "xyz"
MM = 1e3


def _along(vector: np.ndarray) -> str:
    """'2.0 mm along +x (and 1.0 mm along -z)' for the components above the COM tolerance."""
    parts = [
        f"{abs(v) * MM:.3g} mm along {'+' if v > 0 else '-'}{AXES[k]}" for k, v in enumerate(vector) if abs(v) > COM_ATOL
    ]
    return parts[0] if len(parts) == 1 else f"{parts[0]} (and " + ", ".join(parts[1:]) + ")"


def _times(values: np.ndarray) -> str:
    return "(" + ", ".join(f"{v:.6g}" for v in values) + ")"


def _fixed_part(vector: np.ndarray, rot: np.ndarray, order: int) -> np.ndarray:
    """Component of a point that the transformation leaves fixed (its projection on the symmetry plane/axis)."""
    return sum(np.linalg.matrix_power(rot, k) @ vector for k in range(order)) / order


def _mismatch_messages(a: LinkInertial, b: LinkInertial, rot: np.ndarray, order: int):
    """Sequential checks of one link A against the image of its partner B; yields (check, magnitude, message).

    For a link mapped onto itself (A is B) the same checks compare the link with its own image, i.e. they test
    invariance under the transformation. Order: joint frame, mass, COM, inertia (trace, principal moments, products of
    inertia), armature.
    """
    same = a.name == b.name
    def label(link: LinkInertial) -> str:
        return "the base link" if link.name == "base" else f"link {link.name}"

    A, B = label(a), (label(b) if not same else "its own image")
    frame = "base frame" if a.name == "base" else "joint frame"
    # 1. joint frame
    if same:
        frame_error = a.frame_origin - _fixed_part(a.frame_origin, rot, order)
        subject = f"the {frame} of {A} is off the symmetry plane/axis of the transformation by"
    else:
        frame_error = a.frame_origin - rot @ b.frame_origin
        subject = f"the {frame} of {A} is offset relative to the image of {B} by"
    if np.abs(frame_error).max() > COM_ATOL:
        yield "joint frame", float(np.linalg.norm(frame_error)), f"{subject} {_along(frame_error)}."
    # 2. mass
    scale = 1.0
    mass_ratio = a.mass / b.mass
    if not same and abs(mass_ratio - 1) > MASS_RTOL:
        scale = mass_ratio
        yield "mass", abs(mass_ratio - 1), (
            f"the mass of {A} is {mass_ratio:.6g} times the mass of {B} ({a.mass:.6g} kg vs {b.mass:.6g} kg)."
        )
    # 3. centre of mass: relative to the joint frame, then distance to the reference frame
    com_a, com_b = a.com - a.frame_origin, b.com - b.frame_origin
    if same:
        com_error = com_a - _fixed_part(com_a, rot, order)
        who = f"the centre of mass of {A}, relative to its {frame}, is off the symmetry plane/axis by"
    else:
        com_error = com_a - rot @ com_b
        who = f"the centre of mass of {A}, relative to its {frame}, is offset relative to the image of {B} by"
    if np.abs(com_error).max() > COM_ATOL:
        yield "com", float(np.linalg.norm(com_error)), f"{who} {_along(com_error)}."
    if not same:
        distance_a, distance_b = np.linalg.norm(a.com), np.linalg.norm(b.com)
        if abs(distance_a - distance_b) > COM_ATOL:
            yield "com norm", abs(distance_a - distance_b), (
                f"the centre of mass of {A} is {distance_a * MM:.4g} mm from the reference frame origin, "
                f"{'farther' if distance_a > distance_b else 'closer'} by {abs(distance_a - distance_b) * MM:.3g} mm "
                f"than that of {B} ({distance_b * MM:.4g} mm)."
            )
    # 4. inertia about the COM: trace first (conjugation invariant), then principal moments, then products of inertia
    target = scale * (rot @ b.inertia @ rot.T)
    big = max(np.abs(a.inertia).max(), np.finfo(float).tiny)
    if np.abs(a.inertia - target).max() / big > INERTIA_RTOL:
        note = f" (after scaling B by the mass ratio {scale:.3g})" if scale != 1.0 else ""
        vs = f"the image of {B}" if not same else "its own image"
        trace_ratio = np.trace(a.inertia) / np.trace(target)
        if abs(trace_ratio - 1) > INERTIA_RTOL:
            diag = np.diag(a.inertia) / np.diag(target)
            yield "inertia trace", abs(trace_ratio - 1), (
                f"the trace of the inertia of {A} is {trace_ratio:.6g} times that of {vs}{note}; "
                f"Ixx, Iyy, Izz are {_times(diag)} times those of {vs}."
                + (
                    " The inertia equals the partner's unscaled: it does not follow the mass difference."
                    if scale != 1.0 and abs(trace_ratio * scale - 1) < 1e-3
                    else ""
                )
            )
        else:
            moments_a, moments_b = np.linalg.eigvalsh(a.inertia), np.linalg.eigvalsh(target)
            if np.abs(moments_a - moments_b).max() / moments_a.max() > INERTIA_RTOL:
                yield "inertia principal moments", float(np.abs(moments_a / moments_b - 1).max()), (
                    f"same trace, but the principal moments of {A} are {_times(moments_a / moments_b)} times those of "
                    f"{vs}{note}: the link is not a (scaled) mirror image."
                )
            else:
                names = [("Ixy", 0, 1), ("Ixz", 0, 2), ("Iyz", 1, 2)]
                wrong = [
                    (n, a.inertia[i, k], target[i, k]) for n, i, k in names if abs(a.inertia[i, k] - target[i, k]) / big > INERTIA_RTOL
                ]
                parts = []
                for n, va, vt in wrong:
                    parts.append(
                        f"{n} = {va:.3g} vs {vt:.3g} kg m^2"
                        + (f" ({va / vt:.3g} times" + (", sign flipped)" if va / vt < 0 else ")") if abs(vt) > INERTIA_RTOL * big else " (should vanish)")
                    )
                yield "inertia products", float(np.abs(a.inertia - target).max() / big), (
                    f"same trace and principal moments, but the products of inertia of {A} differ from {vs}{note}: "
                    + "; ".join(parts)
                    + (". The inertia axes are rotated/mirrored relative to the partner's." if not same else
                       ". They must be invariant under the transformation (a product of inertia flips sign under a reflection "
                       "normal to one of its axes).")
                )
    # 5. armature
    if not same and abs(a.armature - b.armature) > ARMATURE_ATOL:
        yield "armature", abs(a.armature - b.armature), (
            f"the reflected-rotor inertia (armature) of {A} is {a.armature:.3g} vs {b.armature:.3g} for {B}."
        )


def diagnose_inertial_asymmetry(
    robot_id: str,
    transformations: list[str] | None = None,
    *,
    backend: str = "mujoco",
    model: Any | None = None,
) -> AsymmetryReport:
    """Sequentially test the mass, COM, inertia and armature symmetry of every link a symmetry transformation acts on.

    ``transformations`` names entries of the robot's symmetry.yaml, e.g. ``["sagittal"]`` (default: all of them).
    ``backend`` defaults to ``"mujoco"``; pass ``model`` for your own instance.
    """
    robot = robot_id.lower()
    robot_spec = load_robot_spec(robot)
    available = {**(load_symmetry_spec(robot) or {}).get("generators", {}), **commented_generators(robot)}
    names = list(available) if transformations is None else list(transformations)
    unknown = [n for n in names if n not in available]
    if unknown:
        raise ValueError(f"Unknown symmetry transformations {unknown} for {robot!r}; available: {list(available)}.")
    ref = BACKENDS[backend](robot_spec, model)
    if ref.link_inertials is None:
        raise ValueError(f"Backend {backend!r} does not expose link inertial data.")
    links, base = ref.link_inertials(ref.nominal)
    joint_names = robot_spec["coordinates"]["joint_positions"]
    branch_of = {
        joint: branch
        for branch, spec in robot_spec["kinematic_branches"].items()
        for joints in spec["instances"].values()
        for joint in joints
    }

    findings: list[AsymmetryFinding] = []
    checked: dict[str, int] = {}
    for name in names:
        reps, element, order = _generator_element(robot_spec, name, available[name])
        q_matrix = np.asarray(reps["Q_js"](element), dtype=float)
        rot = np.asarray(reps["R3"](element), dtype=float)
        seen, count = set(), 0
        items = [(links[i], links[int(np.argmax(np.abs(q_matrix[i])))], branch_of[joint_names[i]]) for i in range(len(links))]
        if base is not None:
            items.append((base, base, "base"))
        for link, image, branch in items:
            key = frozenset((link.name, image.name))
            if key in seen:
                continue
            seen.add(key)
            count += 1
            for check, magnitude, message in _mismatch_messages(link, image, rot, order):
                findings.append(AsymmetryFinding(name, branch, link.name, image.name, check, magnitude, message))
        checked[name] = count
    return AsymmetryReport(robot, backend, checked, tuple(findings))
