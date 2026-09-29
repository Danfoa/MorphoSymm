"""Simulator-free construction and loading of robot group representations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import re

import numpy as np
from escnn.group import change_basis, cyclic_group, dihedral_group, direct_product

from morpho_symm.catalogue import load_robot_spec, load_symmetry_spec, resolve_subgroup
from morpho_symm.utils.algebra_utils import gen_permutation_matrix, permutation_matrix
from morpho_symm.utils.rep_theory_utils import escnn_representation_form_mapping
from morpho_symm.utils.robot_utils import generate_euclidean_space_representations, get_escnn_group, load_symmetric_system


def load_robot_symmetry(
    robot_name: str,
    group: str | None = None,
    *,
    generators: Sequence[str] | None = None,
    joint_space_order: Sequence[str] | None = None,
    joint_order: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Return robot representations without loading a robot model.

    Each robot has a single symmetry specification for its full group. Select the
    full group with ``group=None``, a named subgroup with ``group="K4"``/``"C2"``,
    or any subset of the named generators with ``generators=["sagittal"]``.
    Existing configurations remain available as a fallback for other robots.
    """
    robot_id = robot_name.strip().lower()
    robot_spec = load_robot_spec(robot_id)
    symmetry_spec = load_symmetry_spec(robot_id)

    if robot_spec is not None and symmetry_spec is not None:
        label, selected = resolve_subgroup(symmetry_spec, group, generators)
        reps, canonical_order = _compile_config(robot_spec, label, selected)
    else:
        if generators is not None:
            raise ValueError(f"Generator selection needs a native catalogue entry; none exists for {robot_id!r}.")
        legacy_name = _legacy_profile_name(robot_id, group.lower() if group else None)
        group_object = load_symmetric_system(robot_name=legacy_name, return_robot=False)
        reps = dict(group_object.representations)
        canonical_order = tuple((robot_spec or {}).get("coordinates", {}).get("joint_positions", ())) or None

    if joint_order is not None and joint_space_order is not None:
        raise ValueError("Use only one of joint_space_order or joint_order.")
    requested_order = joint_space_order if joint_space_order is not None else joint_order
    if requested_order is not None:
        if canonical_order is None:
            raise ValueError(
                f"No canonical joint order is registered for {robot_id!r}; add coordinates.joint_positions "
                "to its robot.yaml before requesting a custom order."
            )
        requested = tuple(requested_order)
        _validate_joint_order(requested, canonical_order)
        if requested != tuple(canonical_order):
            p = permutation_matrix([canonical_order.index(name) for name in requested])
            reps["Q_js"] = change_basis(reps["Q_js"], p, name="Q_js")
            if reps["TqQ_js"].size == len(requested):
                reps["TqQ_js"] = change_basis(reps["TqQ_js"], p, name="TqQ_js")
    return dict(reps)


def _legacy_profile_name(robot_id: str, profile: str | None) -> str:
    if profile is None:
        return robot_id
    suffix = {"k4": "k4", "klein4": "k4", "c2": "c2"}.get(profile)
    if suffix is None:
        raise ValueError(f"No built-in symmetry profile {profile!r} for robot {robot_id!r}.")
    return f"{robot_id}-{suffix}"


def _compile_config(
    robot_spec: Mapping[str, Any], label: str, generators: Mapping[str, Any]
) -> tuple[dict[str, Any], tuple[str, ...]]:
    branches = robot_spec.get("kinematic_branches")
    order = tuple(robot_spec.get("coordinates", {}).get("joint_positions", ()))
    if not order:
        raise ValueError("robot.yaml must define coordinates.joint_positions.")
    if not isinstance(branches, Mapping) or not branches or not generators:
        raise ValueError("robot.yaml must define non-empty 'kinematic_branches' and the selection must have generators.")
    _validate_branch_coverage(order, branches)

    group = _finite_group(label)
    if len(generators) != len(group.generators):
        raise ValueError(f"Group {label!r} needs {len(group.generators)} generators; YAML defines {len(generators)}.")
    q_matrices, spatial_matrices = {}, {}
    for generator, specification in zip(group.generators, generators.values()):
        if not isinstance(specification, Mapping):
            raise ValueError("Each generator specification must be a mapping.")
        permutation, signs = _joint_action(order, branches, specification)
        q_matrices[generator] = gen_permutation_matrix(permutation, signs)
        spatial_matrices[generator] = _spatial_generator(specification.get("euclidean", {}))

    q_rep = _rep_from_generators(group, q_matrices)
    q_rep.name = "Q_js"
    _check_homomorphism(group, q_rep, "Q_js")
    tangent_rep = _rep_from_generators(group, {g: matrix.copy() for g, matrix in q_matrices.items()})
    tangent_rep.name = "TqQ_js"
    r3 = _rep_from_generators(group, spatial_matrices)
    r3.name = "R3"
    _check_homomorphism(group, r3, "R3")
    e3 = r3 + group.trivial_representation
    e3.name = "E3"
    pseudo_matrices = {g: np.linalg.det(matrix) * matrix for g, matrix in spatial_matrices.items()}
    r3_pseudo = _rep_from_generators(group, pseudo_matrices)
    r3_pseudo.name = "R3_pseudo"
    e3_pseudo = r3_pseudo + group.trivial_representation
    e3_pseudo.name = "E3_pseudo"
    flat = {g: r3(g) @ r3(~g).T for g in group.elements}
    so3_flat = escnn_representation_form_mapping(group, flat)
    so3_flat.name = "SO3_flat"
    return (
        {"Q_js": q_rep, "TqQ_js": tangent_rep, "R3": r3, "R3_pseudo": r3_pseudo,
         "E3": e3, "E3_pseudo": e3_pseudo, "SO3_flat": so3_flat},
        order,
    )


def _finite_group(label: str) -> Any:
    """Build an abstract finite group directly, without ESCNN's 3D GSpace machinery.

    The spatial action is supplied by the profile's generators, so only the
    abstract group and its generator ordering are needed here.
    """
    match = re.fullmatch(r"([A-Za-z]+)(\d+)", label) or (re.fullmatch(r"[Cc]\d+([xX][Cc]\d+)+", label) and re.match(r"([A-Za-z]+)(\d+)", label))
    if match is None:
        raise ValueError(f"Unknown group label {label!r}; expected e.g. 'C2', 'K4' or 'D4'.")
    if "x" in label.lower():
        factors = [_finite_group(part) for part in re.split("[xX]", label)]
        result = factors[0]
        for factor in factors[1:]:
            result = direct_product(result, factor)
        return result
    kind, order = match.group(1).lower(), int(match.group(2))
    if kind == "c" and order >= 2:
        return cyclic_group(order)
    if kind == "k" and order == 4:
        return direct_product(cyclic_group(2), cyclic_group(2))
    if kind == "d" and order >= 2 and order % 2 == 0:
        return dihedral_group(order // 2)
    raise NotImplementedError(f"Group {label!r} is not supported by the native catalogue compiler.")


def _rep_from_generators(group: Any, generator_matrices: Mapping[Any, np.ndarray]) -> Any:
    """Extend generator matrices to every group element by closure under right multiplication."""
    dimension = next(iter(generator_matrices.values())).shape[0]
    matrices = {group.identity: np.eye(dimension)}
    frontier = [group.identity]
    while frontier:
        element = frontier.pop()
        for generator, matrix in generator_matrices.items():
            product = element @ generator
            if product not in matrices:
                matrices[product] = matrices[element] @ matrix
                frontier.append(product)
    if len(matrices) != group.order():
        raise ValueError(f"Generators only span {len(matrices)} of {group.order()} elements of {group.name}.")
    return escnn_representation_form_mapping(group, matrices)


def _check_homomorphism(group: Any, rep: Any, name: str, atol: float = 1e-9) -> None:
    """Verify rho(a b) = rho(a) rho(b) for every pair of elements."""
    for a in group.elements:
        for b in group.elements:
            if not np.allclose(rep(a @ b), rep(a) @ rep(b), atol=atol):
                raise ValueError(
                    f"{name} is not a homomorphism of {group.name}: rho({a}.{b}) != rho({a})rho({b}). "
                    "Check that the selected generators satisfy the group relations."
                )


def _spatial_generator(specification: Mapping[str, Any]) -> Any:
    """Compile zero-translation rotations/reflections into orthogonal matrices."""
    if "reflection" in specification:
        normal = np.asarray(specification["reflection"].get("normal"), dtype=float)
        if normal.shape != (3,) or not np.all(np.isfinite(normal)) or np.linalg.norm(normal) == 0:
            raise ValueError("A euclidean reflection needs a finite, non-zero 3D normal.")
        normal /= np.linalg.norm(normal)
        return np.eye(3) - 2.0 * np.outer(normal, normal)
    if "rotation" in specification:
        rotation = specification["rotation"]
        axis = np.asarray(rotation.get("axis"), dtype=float)
        angle = float(rotation.get("angle", 0.0))
        if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) == 0:
            raise ValueError("A euclidean rotation needs a finite, non-zero 3D axis.")
        if not np.isfinite(angle):
            raise ValueError("A euclidean rotation angle must be finite and in radians.")
        axis /= np.linalg.norm(axis)
        cross = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        return np.eye(3) + np.sin(angle) * cross + (1.0 - np.cos(angle)) * (cross @ cross)
    if not specification:
        return np.eye(3)
    raise ValueError("Spatial generator must define a reflection or rotation.")


def _validate_branch_coverage(order: tuple[str, ...], branches: Mapping[str, Any]) -> None:
    covered = []
    for name, branch in branches.items():
        dofs, instances = tuple(branch.get("dofs", ())), branch.get("instances")
        if not dofs or not isinstance(instances, Mapping) or not instances:
            raise ValueError(f"Branch {name!r} must define 'dofs' and non-empty 'instances'.")
        for instance, joints in instances.items():
            joints = tuple(joints)
            if len(joints) != len(dofs):
                raise ValueError(f"Branch {name!r}/{instance!r} must list one joint for each DoF.")
            covered.extend(joints)
    if len(set(order)) != len(order) or len(set(covered)) != len(covered) or set(order) != set(covered):
        raise ValueError("Branch instances must cover every unique canonical joint exactly once.")


def _joint_action(order: tuple[str, ...], branches: Mapping[str, Any], spec: Mapping[str, Any]):
    permutation, signs = list(range(len(order))), [1] * len(order)
    actions = spec.get("kinematic_branches", {})
    unknown = set(actions) - set(branches)
    if unknown:
        raise ValueError(f"Generator refers to unknown branches: {sorted(unknown)}")
    for branch_name, branch in branches.items():
        instances = branch["instances"]
        dofs = tuple(branch["dofs"])
        action = actions.get(branch_name, {})
        target_instances = tuple(instances)
        source_instances = tuple(action.get("instances", target_instances))
        if len(source_instances) != len(target_instances) or set(source_instances) != set(target_instances):
            raise ValueError(f"Generator instance labels for {branch_name!r} must reorder all declared instances once.")
        target_dofs = dofs
        signed_source_dofs = tuple(action.get("dofs", target_dofs))
        if len(signed_source_dofs) != len(target_dofs):
            raise ValueError(f"Generator DoF labels for {branch_name!r} must match its declared DoF dimension.")
        source_dofs, dof_signs = [], []
        for label in signed_source_dofs:
            if not isinstance(label, str) or not label:
                raise ValueError(f"Invalid signed DoF label {label!r} in branch {branch_name!r}.")
            sign = -1 if label.startswith("-") else 1
            source = label[1:] if label.startswith(("-", "+")) else label
            if not source or source not in dofs:
                raise ValueError(f"Unknown source DoF label {label!r} in branch {branch_name!r}.")
            source_dofs.append(source)
            dof_signs.append(sign)
        if len(set(source_dofs)) != len(dofs):
            raise ValueError(f"Generator DoF labels for {branch_name!r} must be a permutation of {dofs!r}.")
        for target_instance, source_instance in zip(target_instances, source_instances):
            target_joints = tuple(instances[target_instance])
            source_joints = tuple(instances[source_instance])
            for target_dof_index, target_dof in enumerate(target_dofs):
                source_dof_index = dofs.index(source_dofs[target_dof_index])
                row = order.index(target_joints[target_dof_index])
                permutation[row] = order.index(source_joints[source_dof_index])
                signs[row] = dof_signs[target_dof_index]
    if sorted(permutation) != list(range(len(order))):
        raise ValueError("Compiled joint action is not a permutation.")
    return permutation, signs




def _validate_joint_order(requested: tuple[str, ...], canonical: Sequence[str]) -> None:
    if len(requested) != len(canonical) or set(requested) != set(canonical):
        raise ValueError("joint_order must contain each canonical joint name exactly once.")
