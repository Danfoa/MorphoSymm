"""Simulator-agnostic static visualization of robots, symmetric copies and vector data.

Every function takes the scene (and robot instances) it should act on and never exposes simulator objects: a
``Scene`` and a ``Robot`` are opaque handles. The backend ("mujoco", or "simple"/"meshcat" for
Pinocchio + Meshcat) is chosen once in ``create_scene``.
No simulation is stepped; the simulators are used as static renderers.
"""

from __future__ import annotations

import pathlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from morpho_symm.catalogue import load_robot_spec
from morpho_symm.utils.backend.base import RGBA, CameraSpec, RenderBackend, Robot

__all__ = [
    "CameraSpec",
    "Robot",
    "Scene",
    "create_scene",
    "load_robot",
    "spawn_robot_copy",
    "set_robot_state",
    "tint_robot",
    "sample_joint_state",
    "robot_scale",
    "get_center_of_mass",
    "get_contact_candidates",
    "get_frame_positions",
    "draw_vector",
    "draw_sphere",
    "draw_plane",
    "draw_floor",
    "render_view",
    "render_orbit",
    "save_frames",
    "show",
]

FLOOR_GRAY = 1.0  # white surface with thin black grid lines


@dataclass
class Scene:
    """Opaque handle to a static scene of one simulator."""

    backend: RenderBackend
    robots: list[Robot] = field(default_factory=list)


def _backend_class(name: str) -> type[RenderBackend]:
    if name == "mujoco":
        from morpho_symm.utils.backend.mujoco_backend import MujocoBackend

        return MujocoBackend
    if name in ("simple", "meshcat"):  # Pinocchio model, drawn with Pinocchio's Meshcat visualizer
        from morpho_symm.utils.backend.meshcat_backend import MeshcatBackend

        return MeshcatBackend
    raise ValueError(f"Unknown visualization backend {name!r}; available: 'mujoco', 'simple' (alias 'meshcat').")


def create_scene(backend: str = "mujoco", gui: bool = False, **sim_kwargs: Any) -> Scene:
    """Create an empty scene rendered by ``backend``. ``sim_kwargs`` are forwarded to the simulator."""
    return Scene(_backend_class(backend)(gui=gui, **sim_kwargs))


# -- robots --------------------------------------------------------------------------------------------------------
def load_robot(scene: Scene, robot_id: str, *, model: Any | None = None) -> Robot:
    """Load a catalogue robot (unmodified ``robot_descriptions`` model, or your own simulator ``model``)."""
    spec = load_robot_spec(robot_id.lower())
    if spec is None:
        raise ValueError(f"No catalogue entry for {robot_id!r}.")
    robot = Robot(robot_id.lower(), spec, scene.backend.load_reference(spec, model))
    scene.backend.add_robot(robot)
    scene.robots.append(robot)
    set_robot_state(scene, robot, np.zeros(len(robot.ref.joints)), np.eye(4))
    return robot


def spawn_robot_copy(scene: Scene, robot: Robot) -> Robot:
    """Add another instance of the same robot (sharing its model) to the scene."""
    copy = Robot(robot.robot_id, robot.spec, robot.ref)
    scene.backend.add_robot(copy)
    scene.robots.append(copy)
    set_robot_state(scene, copy, np.zeros(len(copy.ref.joints)), np.eye(4))
    return copy


def _model_q(robot: Robot, q_js: np.ndarray) -> np.ndarray:
    """Joint state in canonical coordinates -> the simulator's generalized position (base at the identity)."""
    return robot.ref.set_joints(robot.ref.nominal, np.asarray(q_js, dtype=float))


def set_robot_state(scene: Scene, robot: Robot, q_js: np.ndarray, base_pose: np.ndarray) -> None:
    """Pose a robot: canonical joint positions ``q_js`` and the 4x4 world pose of its base frame."""
    robot.q_js, robot.base_pose = np.asarray(q_js, dtype=float), np.asarray(base_pose, dtype=float)
    scene.backend.set_state(robot, _model_q(robot, q_js), robot.base_pose)


_ROBOT, _LEG1, _LEG2, _LEG3, _LEG4 = (
    (0.054, 0.415, 0.505),  # teal
    (0.698, 0.376, 0.082),  # orange
    (0.260, 0.263, 0.263),  # grey
    (0.800, 0.480, 0.000),  # yellow
    (0.710, 0.703, 0.703),  # light grey
)


def _limb_color(joint_name: str, alpha: float) -> RGBA:
    """Palette of gym-quadruped's ``change_robot_appearance``, keyed on the canonical joint name."""
    name = joint_name.lower()
    if any(s in name for s in ("fl_", "lf_", "left", "_0")):
        return (*_LEG1, alpha)
    if any(s in name for s in ("fr_", "rf_", "right", "_120")):
        return (*_LEG2, alpha)
    if any(s in name for s in ("rl_", "hl_", "lh_")):
        return (*_LEG3, alpha)
    if any(s in name for s in ("rr_", "hr_", "rh_")):
        return (*_LEG4, alpha)
    return (*_ROBOT, alpha)


def tint_robot(scene: Scene, robot: Robot, alpha: float = 1.0) -> None:
    """Color the symmetric limbs of a robot so that permuted limbs are recognisable across copies."""
    names = robot.spec["coordinates"]["joint_positions"]
    scene.backend.set_colors(robot, {n: _limb_color(n, alpha) for n in names}, (*_ROBOT, alpha))


# -- kinematic queries (simulator-independent: they go through the robot's reference model) -------------------------
def sample_joint_state(robot: Robot, rng: np.random.Generator, angle_sweep: float = np.radians(15.0)) -> np.ndarray:
    """Random canonical joint positions around the zero configuration: uniform in +-``angle_sweep`` (radians),
    intersected with the joint limits."""
    values = []
    for slot in robot.ref.joints:
        low, high = max(slot.span[0], -angle_sweep), min(slot.span[1], angle_sweep)
        values.append(rng.uniform(low, high) if low < high else 0.5 * (slot.span[0] + slot.span[1]))
    return np.array(values)


def _to_world(robot: Robot, points: np.ndarray) -> np.ndarray:
    return points @ robot.base_pose[:3, :3].T + robot.base_pose[:3, 3]


def get_center_of_mass(robot: Robot) -> np.ndarray:
    """World position of the robot's centre of mass in its current state."""
    return _to_world(robot, robot.ref.center_of_mass(_model_q(robot, robot.q_js)))


def get_contact_candidates(robot: Robot, count: int = 4) -> np.ndarray:
    """World positions of up to ``count`` well-separated end effectors (feet, hands), farthest from the base first."""
    points = robot.ref.end_effectors(_model_q(robot, robot.q_js))
    order = np.argsort(-np.linalg.norm(points, axis=1))
    scale, chosen = robot_scale(robot), []
    for index in order:
        if all(np.linalg.norm(points[index] - points[k]) > 0.15 * scale for k in chosen):
            chosen.append(index)
        if len(chosen) == count:
            break
    return _to_world(robot, points[chosen])


def get_frame_positions(robot: Robot, frame_names: tuple[str, ...]) -> np.ndarray:
    """World positions of named robot frames (feet, tools) in the robot's current state."""
    return _to_world(robot, robot.ref.frame_positions(_model_q(robot, robot.q_js), tuple(frame_names)))


def robot_scale(robot: Robot) -> float:
    """Characteristic length of the robot: the reach of its end effectors from the base at the nominal pose."""
    points = robot.ref.end_effectors(robot.ref.nominal)
    return max(0.2, float(np.linalg.norm(points, axis=1).max()))


# -- decorations -----------------------------------------------------------------------------------------------------
def draw_vector(scene: Scene, origin: np.ndarray, vector: np.ndarray, color: RGBA, length: float | None = None) -> None:
    """Draw an arrow from ``origin`` along ``vector`` (rescaled to ``length`` metres if given)."""
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)
    if norm < 1e-9:
        return
    length = norm if length is None else length
    scene.backend.draw_arrow(np.asarray(origin, float), vector / norm * length, color, radius=max(0.004, 0.05 * length))


def draw_sphere(scene: Scene, position: np.ndarray, radius: float, color: RGBA) -> None:
    scene.backend.draw_sphere(np.asarray(position, float), radius, color)


def _frame_with_z(normal: np.ndarray) -> np.ndarray:
    z = np.asarray(normal, float) / np.linalg.norm(normal)
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = helper - np.dot(helper, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


def draw_plane(scene: Scene, normal: np.ndarray, position: np.ndarray, color: RGBA, half_size: float) -> None:
    """Draw a thin square patch centred at ``position`` and orthogonal to ``normal``."""
    scene.backend.draw_box(
        np.asarray(position, float), _frame_with_z(normal), np.array([half_size, half_size, 0.004]), color
    )


def draw_floor(scene: Scene, half_size: float = 4.0, spacing: float = 0.5, height: float = 0.0) -> None:
    """White floor with a thin black grid, drawn identically by every backend."""
    gray = (FLOOR_GRAY, FLOOR_GRAY, FLOOR_GRAY, 1.0)
    thickness = 0.004
    scene.backend.draw_box(
        np.array([0.0, 0.0, height - thickness]), np.eye(3), np.array([half_size, half_size, thickness]), gray
    )
    line, ticks = (0.0, 0.0, 0.0, 1.0), np.arange(-half_size, half_size + 1e-9, spacing)
    for t in ticks:
        scene.backend.draw_box(
            np.array([t, 0.0, height + 0.0005]), np.eye(3), np.array([0.004, half_size, 0.0005]), line
        )
        scene.backend.draw_box(
            np.array([0.0, t, height + 0.0005]), np.eye(3), np.array([half_size, 0.004, 0.0005]), line
        )


# -- rendering -------------------------------------------------------------------------------------------------------
def render_view(scene: Scene, camera: CameraSpec) -> np.ndarray:
    """Render the scene from ``camera``; returns an (height, width, 3) uint8 image."""
    return scene.backend.render(camera)


def render_orbit(
    scene: Scene,
    target: tuple[float, float, float],
    distance: float,
    *,
    frames: int = 60,
    periods: int = 1,
    init_roll_pitch_yaw: tuple[float, float, float] = (0.0, -35.0, 0.0),
    pitch_sin_amplitude: float = 20.0,
    width: int = 812,
    height: int = 812,
    fov: float = 60.0,
    shadows: bool = False,
) -> list[np.ndarray]:
    """Frames of a camera orbiting ``target`` (yaw sweeps 360 degrees per period, pitch oscillates)."""
    roll, pitch0, yaw0 = init_roll_pitch_yaw
    images = []
    for i in range(frames):
        phase = i / frames
        camera = CameraSpec(
            target=target,
            distance=distance,
            yaw=yaw0 + 360.0 * periods * phase,
            pitch=pitch0 - pitch_sin_amplitude * np.sin(2 * np.pi * phase),
            roll=roll,
            fov=fov,
            width=width,
            height=height,
            shadows=shadows,
        )
        images.append(render_view(scene, camera))
    return images


def save_frames(
    frames: list[np.ndarray], path: str | pathlib.Path, *, gif_fps: int | None = None
) -> list[pathlib.Path]:
    """Write frames as PNGs (``path`` is a stem) or, with ``gif_fps``, as a single GIF at ``path``.gif."""
    import imageio.v2 as imageio

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if gif_fps is not None:
        target = path.with_suffix(".gif")
        imageio.mimsave(target, frames, duration=1000 / gif_fps, loop=0)
        return [target]
    written = []
    for i, frame in enumerate(frames):
        target = path.parent / f"{path.name}-{i}.png"
        imageio.imwrite(target, frame)
        written.append(target)
    return written


def show(scene: Scene, camera: CameraSpec | None = None) -> None:
    """Open an interactive viewer showing the same scene as ``render_view`` (blocks until the window is closed)."""
    scene.backend.run_interactive(camera or CameraSpec())
