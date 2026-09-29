"""Reference-model adapters used by the kinetic-energy validator.

Each adapter binds the canonical joint coordinates of a catalogue robot to one
simulator's coordinates and exposes the mass matrix. Models come from
``robot_descriptions`` (MJCF for ``mujoco``, URDF for ``simple``/Pinocchio); users
may instead pass their own model instance for robots that ``robot_descriptions``
does not provide in the requested format.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


class ModelNotAvailableError(RuntimeError):
    """Raised when no reference model can be obtained from robot_descriptions."""


@dataclass(frozen=True)
class LinkInertial:
    """Inertial data of the rigid link moved by one canonical joint, in the world (= base, at identity) frame.

    Fixed (welded) child bodies are lumped into the link. ``inertia`` is about the link's own COM.
    """

    name: str
    mass: float
    com: np.ndarray
    inertia: np.ndarray
    armature: float = 0.0
    frame_origin: np.ndarray = field(default_factory=lambda: np.zeros(3))  # joint-frame origin


@dataclass(frozen=True)
class JointSlot:
    """Where one canonical scalar joint lives in a backend's generalized coordinates.

    ``qpos`` has one index for a scalar joint or two (cos, sin) for a continuous joint;
    the backend coordinate is ``canonical + offset``.
    """

    qpos: tuple[int, ...]
    qvel: int
    offset: float = 0.0
    span: tuple[float, float] = (-1.0, 1.0)  # canonical sampling interval


@dataclass(frozen=True)
class ReferenceModel:
    """Backend-neutral view of a floating- or fixed-base robot."""

    name: str
    nv: int
    nominal: np.ndarray
    joints: tuple[JointSlot, ...]  # canonical order
    mass_matrix: Callable[[np.ndarray], np.ndarray]
    base_q: int | None = None  # start of position (3) + quaternion (4)
    base_v: int | None = None  # start of linear (3) + angular (3) velocity
    quaternion_scalar_first: bool = False
    # q -> (links in canonical joint order, base link or None), used by the inertial-asymmetry diagnosis.
    link_inertials: Callable[[np.ndarray], tuple[list[LinkInertial], LinkInertial | None]] | None = None
    # q -> world position of the robot centre of mass, and q -> (k, 3) world positions of the leaf links (feet, hands).
    center_of_mass: Callable[[np.ndarray], np.ndarray] | None = None
    end_effectors: Callable[[np.ndarray], np.ndarray] | None = None
    # (q, names) -> (k, 3) world positions of named model frames (bodies for MuJoCo, frames for Pinocchio); a body's
    # point is its foot/attachment site or sphere geom when it has one, else its frame origin.
    frame_positions: Callable[[np.ndarray, tuple[str, ...]], np.ndarray] | None = None
    native_model: Any = None  # the simulator model (mujoco.MjModel / pinocchio.Model), for renderers built on top

    def get_joints(self, q: np.ndarray) -> np.ndarray:
        values = []
        for slot in self.joints:
            angle = q[slot.qpos[0]] if len(slot.qpos) == 1 else np.arctan2(q[slot.qpos[1]], q[slot.qpos[0]])
            values.append(angle - slot.offset)
        return np.asarray(values)

    def set_joints(self, q: np.ndarray, canonical: np.ndarray) -> np.ndarray:
        out = np.array(q, copy=True)
        for slot, value in zip(self.joints, canonical):
            angle = value + slot.offset
            if len(slot.qpos) == 1:
                out[slot.qpos[0]] = angle
            else:
                out[slot.qpos[0]], out[slot.qpos[1]] = np.cos(angle), np.sin(angle)
        return out

    def get_base(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Base position and rotation matrix."""
        b = self.base_q
        quat = q[b + 3 : b + 7]
        xyzw = np.roll(quat, -1) if self.quaternion_scalar_first else quat
        return q[b : b + 3].copy(), Rotation.from_quat(xyzw).as_matrix()

    def set_base(self, q: np.ndarray, position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
        out = np.array(q, copy=True)
        b = self.base_q
        xyzw = Rotation.from_matrix(rotation).as_quat()
        out[b : b + 3] = position
        out[b + 3 : b + 7] = np.roll(xyzw, 1) if self.quaternion_scalar_first else xyzw
        return out


def _joint_maps(robot_spec: dict[str, Any], backend_key: str) -> tuple[dict[str, str], dict[str, float]]:
    model_spec = robot_spec.get("models", {}).get(backend_key, {})
    offsets = {**robot_spec["coordinates"].get("offsets", {}), **model_spec.get("joint_offsets", {})}
    return dict(model_spec.get("joint_names", {})), {k: float(v) for k, v in offsets.items()}


def load_mujoco_reference(robot_spec: dict[str, Any], model: Any | None = None) -> ReferenceModel:
    """Bind the canonical joints to a MuJoCo model (MJCF from robot_descriptions, or user-provided)."""
    import mujoco

    robot = robot_spec.get("id", "<unknown>")
    if model is None:
        source = robot_spec.get("models", {}).get("mujoco", {}).get("source")
        hint = "Pass your own mujoco.MjModel via `model=`."
        if not source:
            raise ModelNotAvailableError(f"robot_descriptions has no MJCF model for {robot!r}. {hint}")
        from robot_descriptions.loaders.mujoco import load_robot_description

        model = load_robot_description(source)
    names, offsets = _joint_maps(robot_spec, "mujoco")

    slots = []
    for canonical in robot_spec["coordinates"]["joint_positions"]:
        name = names.get(canonical, canonical)
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"MuJoCo model for {robot!r} has no joint named {name!r}.")
        if int(model.jnt_type[joint_id]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(f"Joint {name!r} must be a scalar (hinge or slide) joint.")
        offset = offsets.get(canonical, 0.0)
        span = (-1.0, 1.0)
        if model.jnt_limited[joint_id]:
            lo, hi = model.jnt_range[joint_id] - offset
            center, radius = (lo + hi) / 2, 0.45 * (hi - lo)
            span = (center - radius, center + radius)
        slots.append(JointSlot((int(model.jnt_qposadr[joint_id]),), int(model.jnt_dofadr[joint_id]), offset, span))

    free = next((i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE), None)
    if robot_spec.get("floating_base", False) and free is None:
        raise ValueError(f"{robot!r} is declared floating-base but its MuJoCo model has no free joint.")
    data = mujoco.MjData(model)

    def mass_matrix(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        dense = np.zeros((model.nv, model.nv))
        try:  # MuJoCo >= 3.3 signature
            mujoco.mj_fullM(model, data, dense)
        except TypeError:
            mujoco.mj_fullM(model, dense, data.qM)
        return dense

    joint_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, names.get(c, c)) for c in robot_spec["coordinates"]["joint_positions"]
    ]

    def link_inertials(q: np.ndarray) -> tuple[list[LinkInertial], LinkInertial | None]:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        owner = np.zeros(model.nbody, dtype=int)  # nearest ancestor body that has a joint (0 = world-welded)
        for b in range(1, model.nbody):
            owner[b] = b if model.body_jntnum[b] > 0 else owner[model.body_parentid[b]]

        def lump(root_body: int, label: str, origin: np.ndarray, armature: float = 0.0) -> LinkInertial:
            bodies = [b for b in range(1, model.nbody) if owner[b] == root_body]
            masses = np.array([model.body_mass[b] for b in bodies])
            positions = np.array([data.xipos[b] for b in bodies])
            total = masses.sum()
            com = (masses[:, None] * positions).sum(0) / total
            inertia = np.zeros((3, 3))
            for b, m, x in zip(bodies, masses, positions):
                rot = data.ximat[b].reshape(3, 3)
                d = x - com
                inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T + m * (d @ d * np.eye(3) - np.outer(d, d))
            return LinkInertial(label, float(total), com, inertia, armature, np.array(origin, dtype=float))

        links = [
            lump(int(model.jnt_bodyid[j]), c, data.xanchor[j], float(model.dof_armature[model.jnt_dofadr[j]]))
            for j, c in zip(joint_ids, robot_spec["coordinates"]["joint_positions"])
        ]
        base = lump(int(model.jnt_bodyid[free]), "base", data.xpos[model.jnt_bodyid[free]]) if free is not None else None
        return links, base

    is_parent = np.zeros(model.nbody, dtype=bool)
    is_parent[model.body_parentid[1:]] = True
    leaves = [b for b in range(1, model.nbody) if not is_parent[b]]

    def center_of_mass(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        masses = model.body_mass[1:]
        return (masses[:, None] * data.xipos[1:]).sum(0) / masses.sum()

    def end_effectors(q: np.ndarray) -> np.ndarray:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        return np.array([data.xpos[b] for b in leaves])

    def frame_positions(q: np.ndarray, frame_names: tuple[str, ...]) -> np.ndarray:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        points = []
        for frame in frame_names:
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, frame)
            if body < 0:
                raise ValueError(f"MuJoCo model of {robot!r} has no body named {frame!r}.")
            sites = [i for i in range(model.nsite) if model.site_bodyid[i] == body]
            spheres = [i for i in range(model.ngeom) if model.geom_bodyid[i] == body and model.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE]
            if sites:
                points.append(data.site_xpos[sites[0]].copy())
            elif spheres:
                points.append(data.geom_xpos[spheres[0]].copy())
            else:
                points.append(data.xpos[body].copy())
        return np.array(points)

    nominal = np.array(model.qpos0, dtype=float)
    reference = ReferenceModel(
        name="mujoco",
        nv=int(model.nv),
        nominal=nominal,
        joints=tuple(slots),
        mass_matrix=mass_matrix,
        base_q=int(model.jnt_qposadr[free]) if free is not None else None,
        base_v=int(model.jnt_dofadr[free]) if free is not None else None,
        quaternion_scalar_first=True,
        link_inertials=link_inertials,
        center_of_mass=center_of_mass,
        end_effectors=end_effectors,
        frame_positions=frame_positions,
        native_model=model,
    )
    return _with_canonical_nominal(reference)


def load_simple_reference(robot_spec: dict[str, Any], model: Any | None = None) -> ReferenceModel:
    """Bind the canonical joints to a Pinocchio model built from the URDF in robot_descriptions."""
    import pinocchio

    robot = robot_spec.get("id", "<unknown>")
    if model is None:
        source = robot_spec.get("models", {}).get("simple", {}).get("source")
        if not source:
            raise ModelNotAvailableError(f"robot.yaml for {robot!r} declares no URDF source. Pass `model=` (pinocchio.Model).")
        from robot_descriptions.loaders.pinocchio import load_robot_description

        floating = robot_spec.get("floating_base", False)
        wrapper = load_robot_description(source, root_joint=pinocchio.JointModelFreeFlyer() if floating else None)
        model = wrapper.model
    names, offsets = _joint_maps(robot_spec, "simple")

    slots = []
    for canonical in robot_spec["coordinates"]["joint_positions"]:
        name = names.get(canonical, canonical)
        if not model.existJointName(name):
            raise ValueError(f"Pinocchio model for {robot!r} has no joint named {name!r}.")
        joint = model.joints[model.getJointId(name)]
        offset = offsets.get(canonical, 0.0)
        if joint.nq == 1:
            lo, hi = model.lowerPositionLimit[joint.idx_q] - offset, model.upperPositionLimit[joint.idx_q] - offset
            center, radius = (lo + hi) / 2, 0.45 * (hi - lo)
            span = (center - radius, center + radius) if np.isfinite(lo + hi) else (-1.0, 1.0)
            qpos = (int(joint.idx_q),)
        elif joint.nq == 2 and joint.nv == 1:  # continuous joint stored as (cos, sin)
            qpos, span = (int(joint.idx_q), int(joint.idx_q) + 1), (-1.5, 1.5)
        else:
            raise ValueError(f"Joint {name!r} must be a scalar or continuous revolute joint.")
        slots.append(JointSlot(qpos, int(joint.idx_v), offset, span))

    data = model.createData()

    def mass_matrix(q: np.ndarray) -> np.ndarray:
        upper = pinocchio.crba(model, data, q)
        return np.triu(upper) + np.triu(upper, 1).T

    floating = model.joints[1].nq == 7 if model.njoints > 1 else False
    joint_ids = [model.getJointId(names.get(c, c)) for c in robot_spec["coordinates"]["joint_positions"]]

    def link_inertials(q: np.ndarray) -> tuple[list[LinkInertial], LinkInertial | None]:
        pinocchio.forwardKinematics(model, data, q)

        def link(jid: int, label: str) -> LinkInertial:
            pose, inertia = data.oMi[jid], model.inertias[jid]
            rot = pose.rotation
            armature = float(model.armature[model.joints[jid].idx_v]) if model.joints[jid].nv == 1 else 0.0
            return LinkInertial(
                label, float(inertia.mass), pose.act(inertia.lever), rot @ inertia.inertia @ rot.T, armature, pose.translation.copy()
            )

        links = [link(j, c) for j, c in zip(joint_ids, robot_spec["coordinates"]["joint_positions"])]
        return links, (link(1, "base") if floating else None)

    frame_children = {f.previousFrame for f in model.frames}
    leaf_frames = [
        i for i, f in enumerate(model.frames) if f.type == pinocchio.FrameType.BODY and i not in frame_children and i > 0
    ]

    def center_of_mass(q: np.ndarray) -> np.ndarray:
        return np.array(pinocchio.centerOfMass(model, data, q))

    def end_effectors(q: np.ndarray) -> np.ndarray:
        pinocchio.framesForwardKinematics(model, data, q)
        return np.array([data.oMf[i].translation for i in leaf_frames])

    def frame_positions(q: np.ndarray, frame_names: tuple[str, ...]) -> np.ndarray:
        pinocchio.framesForwardKinematics(model, data, q)
        return np.array([data.oMf[model.getFrameId(frame)].translation for frame in frame_names])

    reference = ReferenceModel(
        name="simple",
        nv=int(model.nv),
        nominal=np.array(pinocchio.neutral(model), dtype=float),
        joints=tuple(slots),
        mass_matrix=mass_matrix,
        base_q=0 if floating else None,
        base_v=0 if floating else None,
        quaternion_scalar_first=False,
        link_inertials=link_inertials,
        center_of_mass=center_of_mass,
        end_effectors=end_effectors,
        frame_positions=frame_positions,
        native_model=model,
    )
    return _with_canonical_nominal(reference)


def _with_canonical_nominal(reference: ReferenceModel) -> ReferenceModel:
    """Nominal configuration: canonical zero joints, identity base pose."""
    nominal = reference.set_joints(reference.nominal, np.zeros(len(reference.joints)))
    if reference.base_q is not None:
        nominal = reference.__class__(**{**reference.__dict__, "nominal": nominal}).set_base(
            nominal, np.zeros(3), np.eye(3)
        )
    return reference.__class__(**{**reference.__dict__, "nominal": nominal})


BACKENDS = {"mujoco": load_mujoco_reference, "simple": load_simple_reference}
