"""Visualize the effect of a robot's symmetry transformations on its state and on measurements.

For every element g of the symmetry group the script draws a copy of the robot in the symmetric configuration
(g . q_js, and base pose E3(g) X_B E3(g)^T) together with symmetric proprioceptive and exteroceptive data:
the CoM linear/angular momentum (a polar vector and an axial vector), contact forces and the contact surfaces.

The script is simulator-agnostic: it only calls ``morpho_symm.utils.backend.visualization`` and the robot
representations, never a simulator object. The simulator is only used as a static renderer.

    python -m morpho_symm.robot_symmetry_visualization --robot anymal_c --group K4
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np

from morpho_symm import load_robot_symmetry
from morpho_symm.catalogue import load_robot_spec
from morpho_symm.utils.backend import visualization as viz

MOMENTUM_COLORS = ((1.0, 0.6, 0.0, 1.0), (0.533, 0.8, 0.0, 1.0))  # linear (polar), angular (axial)
FORCE_COLOR = (0.59, 0.153, 0.51, 1.0)
PLANE_COLORS = ((0.9, 0.9, 1.0, 0.18), (1.0, 0.9, 0.9, 0.18), (0.9, 1.0, 0.9, 0.18))
SURFACE_COLOR = (0.45, 0.55, 0.58, 0.6)


# Bookkeeping of the end-effector frames used to place contact forces, by robot and simulator. Names are those of the
# model bodies (MuJoCo) / frames (Pinocchio) and depend on the URDF/MJCF. A body's point is its foot/attachment site
# or sphere geom when it has one. Robots that are not listed fall back to their well-separated leaf links.
_QUADRUPED = ("FL_calf", "FR_calf", "RL_calf", "RR_calf")
END_EFFECTORS: dict[str, dict[str, tuple[str, ...]]] = {
    "anymal_b": {"mujoco": ("LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK")},
    "anymal_c": {"mujoco": ("LF_SHANK", "RF_SHANK", "LH_SHANK", "RH_SHANK")},
    "a1": {"mujoco": _QUADRUPED},
    "aliengo": {"mujoco": _QUADRUPED},
    "go1": {"mujoco": _QUADRUPED},
    "go2": {"mujoco": _QUADRUPED},
    "g1": {"mujoco": ("left_ankle_roll_link", "right_ankle_roll_link")},
    "tiago_dual": {
        "mujoco": ("wheel_front_right_link", "wheel_front_left_link", "wheel_rear_right_link", "wheel_rear_left_link")
    },
    "atlas": {"simple": ("l_foot", "r_foot")},
    "cassie": {"simple": ("leftfoot", "rightfoot")},
    "ergocub": {"simple": ("l_sole", "r_sole")},
    "upkie": {"simple": ("left_contact", "right_contact")},
    "iiwa": {"mujoco": ("link7",)},
    "ur5": {"mujoco": ("wrist_3_link",)},
    "ur10": {"mujoco": ("wrist_3_link",)},
}
# Fixed-base manipulators do not touch the ground: no contact surface, the force acts on the tool along +z.
MANIPULATORS = {"iiwa", "ur3", "ur5", "ur10"}


def _isometry_axes(reps, group):
    """Mirror-plane normals and rotation axes of the group's Euclidean action R3."""
    normals, axes = [], []
    for g in group.elements[1:]:
        R = np.asarray(reps["R3"](g), dtype=float)
        if np.isclose(np.linalg.det(R), -1) and np.isclose(np.trace(R), 1):  # reflection: R = I - 2 n n^T
            n = (np.eye(3) - R)[:, np.argmax(np.linalg.norm(np.eye(3) - R, axis=0))]
            normals.append(n / np.linalg.norm(n))
        elif np.isclose(np.linalg.det(R), 1) and not np.allclose(R, np.eye(3)):  # rotation: axis of R - R^T
            a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
            if np.linalg.norm(a) > 1e-9:
                axes.append(a / np.linalg.norm(a))
    unique = lambda vs: [v for i, v in enumerate(vs) if not any(np.allclose(np.abs(v), np.abs(w)) for w in vs[:i])]
    return unique(normals), unique(axes)


BACKEND_INFO = {
    "mujoco": ("MuJoCo (MJCF model)", "MuJoCo passive viewer"),
    "meshcat": ("Pinocchio (URDF model)", "Meshcat (browser)"),
}


def default_backend(robot_id: str) -> str:
    """MuJoCo when the catalogue has an MJCF for the robot, Meshcat (Pinocchio + URDF) otherwise."""
    spec = load_robot_spec(robot_id.lower()) or {}
    return "mujoco" if spec.get("models", {}).get("mujoco", {}).get("source") else "meshcat"


def visualize(
    robot_id: str,
    group: str | None,
    backend: str | None = None,
    *,
    gui: bool = True,
    seed: int | None = None,
    angle_sweep: float = 30.0,
    make_gif: bool = False,
    make_imgs: bool = False,
    out_dir: pathlib.Path = pathlib.Path("outputs/symmetry_visualization"),
    tint: bool = True,
    width: int = 812,
    **sim_kwargs,
) -> list[pathlib.Path]:
    seed = np.random.SeedSequence().entropy % 2**32 if seed is None else seed  # new random state every run
    print(f"Random joint state seed: {seed} (pass --seed {seed} to reproduce).")
    rng = np.random.default_rng(seed)
    chosen = backend
    backend = backend or default_backend(robot_id)
    simulator, renderer = BACKEND_INFO["mujoco" if backend == "mujoco" else "meshcat"]
    print(
        f"Robot '{robot_id}': simulator = {simulator}, visualization backend = {renderer}"
        f"{' (chosen by default: MJCF ' + ('available' if backend == 'mujoco' else 'not available, URDF only') + ')' if chosen is None else ''}."
    )
    reps = load_robot_symmetry(robot_id, group=group)  # no simulator needed for the representations
    G = reps["Q_js"].group
    rep_Q, rep_TQ, rep_E3, rep_R3, rep_R3p = (reps[k] for k in ("Q_js", "TqQ_js", "E3", "R3", "R3_pseudo"))

    scene = viz.create_scene(backend, gui=gui, **sim_kwargs)
    robot = viz.load_robot(scene, robot_id)
    L = viz.robot_scale(robot)  # characteristic length, used to lay out and scale the scene
    offset = max(0.2, 1.8 * L)
    normals, axes = _isometry_axes(reps, G)

    # Place the base away from every mirror plane so that its images do not overlap.
    horizontal = [n for n in normals if abs(n[2]) < 0.5]
    direction = -sum(horizontal) if horizontal else -np.array([1.0, 1.0, 0.0])
    r_B = offset * direction / max(np.linalg.norm(direction), 1e-9) * (1.0 if len(horizontal) < 2 else np.sqrt(2))
    r_B[2] = 1.5 * L
    XB = np.eye(4)
    XB[:3, 3] = r_B
    q_js = viz.sample_joint_state(robot, rng, np.radians(angle_sweep))
    v_js = rng.normal(size=q_js.size)

    # Data whose symmetric versions are drawn: CoM momentum h = [l (polar), k (axial)] and two contact forces.
    h = np.array([0.1, 0.1, 0.0, 0.0, -0.2, -0.2])
    viz.set_robot_state(scene, robot, q_js, XB)
    com = viz.get_center_of_mass(robot) + XB[:3, :3] @ np.array([L, L, 0.05])
    frames = END_EFFECTORS.get(robot_id, {}).get("mujoco" if backend == "mujoco" else "simple")  # meshcat = simple
    contacts = viz.get_frame_positions(robot, frames) if frames else viz.get_contact_candidates(robot, count=4)
    pick = rng.choice(len(contacts), size=min(2, len(contacts)), replace=False)
    manipulator = robot_id in MANIPULATORS
    if manipulator:  # force on the tool, mostly along the upward z axis
        points = [contacts[i] for i in pick]
        forces = [np.array([rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), 1.0]) for _ in pick]
        surfaces = []
    else:  # ground contacts with a horizontal surface whose normal is the upward z axis
        points = [contacts[i] - np.array([0, 0, 0.03]) for i in pick]
        surfaces = [np.eye(3) for _ in pick]
        forces = [s[:, 2] + np.array([2 * rng.random() - 1, 2 * rng.random() - 1, rng.random()]) for s in surfaces]
    forces = [f / np.linalg.norm(f) * 0.8 * L for f in forces]

    # Orbits: one entry per group element g, every quantity transformed with the matching representation.
    for g in G.elements:
        is_identity = g == G.identity
        instance = robot if is_identity else viz.spawn_robot_copy(scene, robot)
        if tint:
            viz.tint_robot(scene, instance)
        E = np.asarray(rep_E3(g), dtype=float)  # homogeneous transformation of the Euclidean space
        R, Rp = np.asarray(rep_R3(g), dtype=float), np.asarray(rep_R3p(g), dtype=float)
        gq_js, _gv_js = np.asarray(rep_Q(g)) @ q_js, np.asarray(rep_TQ(g)) @ v_js
        viz.set_robot_state(scene, instance, gq_js, E @ XB @ E.T)

        gcom = (E @ np.append(com, 1.0))[:3]
        viz.draw_sphere(scene, gcom, 0.05 * L, (0.04, 0.04, 0.04, 1.0))
        for vec, color in zip((R @ h[:3], Rp @ h[3:]), MOMENTUM_COLORS):
            viz.draw_vector(scene, gcom, vec, color, length=0.6 * L)
        for index, (point, force) in enumerate(zip(points, forces)):
            gpoint = (E @ np.append(point, 1.0))[:3]
            viz.draw_vector(scene, gpoint, R @ force, FORCE_COLOR)
            if not manipulator:
                viz.draw_plane(scene, (R @ surfaces[index] @ R.T)[:, 2], gpoint, SURFACE_COLOR, half_size=0.2 * L)

    # Symmetry elements of the group: mirror planes and rotation axes through the origin.
    if not any(abs(n[2]) > 0.5 for n in normals):
        viz.draw_floor(scene, half_size=3.0 * offset, spacing=0.5 * offset)
    for n, color in zip(normals, PLANE_COLORS * 3):
        viz.draw_plane(scene, n, np.zeros(3), color, half_size=1.2 * offset)
    for a in axes:
        viz.draw_vector(scene, -a * offset, a, (0.2, 0.2, 0.2, 1.0), length=2 * offset)
    for axis in np.eye(3):  # world frame
        viz.draw_vector(scene, np.zeros(3), axis, (*axis, 1.0), length=0.1 * offset)

    if gui:
        viz.show(
            scene,
            viz.CameraSpec(distance=offset * 5, yaw=35, pitch=-25, target=(0.0, 0.0, 0.5 * L), width=1000, height=800),
        )
    written = []
    name = f"{robot_id}-{G.name.replace(' ', '')}-{backend}"
    common = dict(target=(0.0, 0.0, 0.5 * L), width=width, height=width)
    if make_gif:
        frames = viz.render_orbit(scene, distance=offset * 5, frames=90, shadows=False, **common)
        written += viz.save_frames(frames, out_dir / f"{name}-symmetries", gif_fps=15)
    elif make_imgs:
        frames = viz.render_orbit(scene, distance=offset * 6, frames=4, pitch_sin_amplitude=0, **common)
        written += viz.save_frames(frames, out_dir / name)
    elif not gui:
        image = viz.render_view(
            scene,
            viz.CameraSpec(distance=offset * 5, yaw=35, pitch=-25, width=width, height=width, target=common["target"]),
        )
        written += viz.save_frames([image], out_dir / name)
    scene.backend.close()
    for path in written:
        print(f"Saved {path}")
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", default="solo", help="catalogue robot id")
    parser.add_argument("--group", default=None, help="(sub)group, e.g. K4 or C2; default: the robot's full group")
    parser.add_argument(
        "--backend",
        default=None,
        choices=["mujoco", "simple", "meshcat"],
        help="default: mujoco if the robot has an MJCF, else meshcat (URDF via Pinocchio, in the browser)",
    )
    parser.add_argument(
        "--gui",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="open the simulator's interactive viewer (default); --no-gui saves an image instead",
    )
    parser.add_argument("--make-gif", action="store_true", help="render an orbiting GIF")
    parser.add_argument("--make-imgs", action="store_true", help="render a few still views")
    parser.add_argument("--seed", type=int, default=None, help="default: random on every run")
    parser.add_argument(
        "--angle-sweep",
        type=float,
        default=30.0,
        help="half-range in degrees of the random joint positions around zero",
    )
    parser.add_argument("--no-tint", action="store_true", help="keep the model's own colors")
    parser.add_argument("--width", type=int, default=812)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("outputs/symmetry_visualization"))
    args = parser.parse_args(argv)
    try:
        visualize(
            args.robot,
            args.group,
            args.backend,
            gui=args.gui,
            seed=args.seed,
            angle_sweep=args.angle_sweep,
            make_gif=args.make_gif,
            make_imgs=args.make_imgs,
            out_dir=args.out_dir,
            tint=not args.no_tint,
            width=args.width,
        )
    except KeyboardInterrupt:  # Ctrl+C: exit quietly
        print("\nInterrupted.")


if __name__ == "__main__":
    main()
