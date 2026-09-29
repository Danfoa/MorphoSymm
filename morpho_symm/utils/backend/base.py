"""Contract between the simulator-agnostic visualization functions and the simulator renderers.

Renderers are static: they place robots and decorations and produce images. They never step a simulation.
Joint state reaches a renderer in *model* coordinates (the backend's own ``q``, with the base at the identity);
the placement of the robot base in the world is a separate rigid transform.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

RGBA = tuple[float, float, float, float]


@dataclass(frozen=True)
class CameraSpec:
    """Orbit camera. Angles in degrees, PyBullet convention: yaw 0 looks along +y, negative pitch looks down."""

    target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    distance: float = 2.0
    yaw: float = 45.0
    pitch: float = -30.0
    roll: float = 0.0
    fov: float = 60.0
    width: int = 812
    height: int = 812
    shadows: bool = True


@dataclass
class Robot:
    """Opaque robot instance handed back to callers; only ``visualization`` functions may use its contents."""

    robot_id: str
    spec: dict[str, Any]
    ref: Any  # ReferenceModel: canonical <-> model coordinates, kinematics queries
    handle: Any = None  # renderer-specific state
    q_js: np.ndarray | None = None
    base_pose: np.ndarray = field(default_factory=lambda: np.eye(4))


class RenderBackend(ABC):
    """What a simulator must provide to be used as a static renderer."""

    name: str

    def __init__(self, gui: bool = False, **sim_kwargs: Any) -> None:
        self.gui = gui

    @abstractmethod
    def load_reference(self, robot_spec: dict[str, Any], model: Any | None) -> Any:
        """Return the ReferenceModel (canonical-joint binding + kinematic queries) for a robot."""

    @abstractmethod
    def add_robot(self, robot: Robot) -> None:
        """Instantiate the robot in the scene (sets ``robot.handle``). Copies of one robot share their model."""

    @abstractmethod
    def set_state(self, robot: Robot, q_model: np.ndarray, base_pose: np.ndarray) -> None:
        """Pose the robot: joint configuration in model coordinates and the 4x4 world pose of its base frame."""

    @abstractmethod
    def set_colors(self, robot: Robot, colors: dict[str, RGBA], base_color: RGBA) -> None:
        """Color the links moved by each canonical joint (and the base link)."""

    @abstractmethod
    def draw_arrow(self, origin: np.ndarray, vector: np.ndarray, rgba: RGBA, radius: float) -> None: ...

    @abstractmethod
    def draw_sphere(self, position: np.ndarray, radius: float, rgba: RGBA) -> None: ...

    @abstractmethod
    def draw_box(self, position: np.ndarray, rotation: np.ndarray, half_extents: np.ndarray, rgba: RGBA) -> None: ...

    @abstractmethod
    def render(self, camera: CameraSpec) -> np.ndarray:
        """Return an (height, width, 3) uint8 image of the current scene."""

    @abstractmethod
    def run_interactive(self, camera: CameraSpec) -> None:
        """Open a window rendering the scene exactly like ``render`` (same look) and block until it is closed."""

    def close(self) -> None:  # pragma: no cover - optional
        pass


def orbit_camera_pose(camera: CameraSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World (position, forward, up) of an orbit camera; shared so every backend frames the scene identically."""
    yaw, pitch, roll = np.radians([camera.yaw, camera.pitch, camera.roll])
    forward = np.array([-np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch), np.sin(pitch)])
    up = np.array([np.sin(yaw) * np.sin(pitch), -np.cos(yaw) * np.sin(pitch), np.cos(pitch)])
    up = np.cos(roll) * up + np.sin(roll) * np.cross(forward, up)
    return np.asarray(camera.target, dtype=float) - camera.distance * forward, forward, up
