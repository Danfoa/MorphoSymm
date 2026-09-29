"""Pinocchio + Meshcat static renderer: several posed copies of one model plus decorations in a browser scene.

Robots are drawn by Pinocchio's ``MeshcatVisualizer`` (one root node per copy), decorations are plain Meshcat
primitives. Nothing is simulated. Meshcat renders in a browser tab: ``render`` opens one (once) and grabs the
canvas with ``Visualizer.get_image``; ``run_interactive`` prints the URL and blocks until interrupted.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import meshcat
import meshcat.geometry as mg
import meshcat.transformations as mtf
import numpy as np
import pinocchio
from pinocchio.visualize import MeshcatVisualizer

from morpho_symm.utils.backend.base import RGBA, CameraSpec, RenderBackend, Robot, orbit_camera_pose
from morpho_symm.validation.backends import load_simple_reference


def _hex(rgba: RGBA) -> int:
    r, g, b = (int(round(255 * c)) for c in rgba[:3])
    return (r << 16) + (g << 8) + b


def _material(rgba: RGBA) -> mg.MeshLambertMaterial:
    return mg.MeshLambertMaterial(color=_hex(rgba), opacity=float(rgba[3]), transparent=rgba[3] < 1.0)


def _transform(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, position
    return T


def _rotation_y_to(vector: np.ndarray) -> np.ndarray:
    """Rotation matrix whose y axis (the axis of Meshcat cylinders and cones) is the direction of ``vector``."""
    y = vector / np.linalg.norm(vector)
    helper = np.array([1.0, 0.0, 0.0]) if abs(y[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    x = helper - np.dot(helper, y) * y
    x /= np.linalg.norm(x)
    return np.column_stack((x, y, np.cross(x, y)))


class MeshcatBackend(RenderBackend):
    name = "meshcat"

    def __init__(self, gui: bool = False, **sim_kwargs: Any) -> None:
        super().__init__(gui, **sim_kwargs)
        self.vis = meshcat.Visualizer(zmq_url=sim_kwargs.get("zmq_url"))
        self.vis["/Background"].set_property("top_color", [1.0, 1.0, 1.0])
        self.vis["/Background"].set_property("bottom_color", [1.0, 1.0, 1.0])
        self.vis["/Grid"].set_property("visible", False)
        self.vis["/Axes"].set_property("visible", False)
        self._set_lights()
        self._wrapper: Any | None = None  # pinocchio RobotWrapper (models + visual geometry) shared by the copies
        self._roots: list[str] = []  # one Meshcat root node per robot copy
        self._count = 0  # decoration counter, used to name nodes
        self._opened = False

    def _set_lights(self) -> None:
        """Approximate the MuJoCo scene: soft ambient/headlight term, one overhead directional light, no shadows.

        Meshcat's default rig is an ambient light, two point lights and a directional "FillLight" placed at
        (-10, -10, 0), which the wrapper transform below moves overhead (the light object keeps its own offset).
        """
        self.vis["/Lights/AmbientLight/<object>"].set_property("intensity", 0.55)  # headlight ambient + diffuse
        for name in ("PointLightNegativeX", "PointLightPositiveX"):
            self.vis[f"/Lights/{name}/<object>"].set_property("intensity", 0.0)
        self.vis["/Lights/FillLight/<object>"].set_property("intensity", 0.6)  # overhead, diffuse 0.6
        self.vis["/Lights/FillLight"].set_transform(mtf.translation_matrix([10.0, 10.0, 5.0]))
        self.vis["/Lights/FillLight/<object>"].set_property("castShadow", False)

    # -- robots --------------------------------------------------------------------------------------------------
    def load_reference(self, robot_spec: dict[str, Any], model: Any | None) -> Any:
        return load_simple_reference(robot_spec, model)

    def _visual_model(self, robot: Robot) -> Any:
        if self._wrapper is None:
            from robot_descriptions.loaders.pinocchio import load_robot_description

            source = robot.spec["models"]["simple"]["source"]
            floating = robot.spec.get("floating_base", False)
            root = pinocchio.JointModelFreeFlyer() if floating else None
            self._wrapper = load_robot_description(source, root_joint=root)
        return self._wrapper

    def add_robot(self, robot: Robot) -> None:
        wrapper = self._visual_model(robot)
        model = robot.ref.native_model
        visual_model = copy.deepcopy(wrapper.visual_model)  # per copy: tinting edits the geometry colors
        names = robot.spec.get("models", {}).get("simple", {}).get("joint_names", {})
        owner_of_joint = {model.getJointId(names.get(c, c)): i for i, c in enumerate(robot.spec["coordinates"]["joint_positions"])}
        owner = []  # canonical joint that moves each visual geometry (-1: the base link)
        for geom in visual_model.geometryObjects:
            joint = geom.parentJoint
            while joint > 0 and joint not in owner_of_joint:
                joint = model.parents[joint]
            owner.append(owner_of_joint.get(joint, -1))
        root_name = f"robot_{len(self._roots)}"
        viz = MeshcatVisualizer(model, wrapper.collision_model, visual_model)
        viz.initViewer(viewer=self.vis, open=False)
        viz.loadViewerModel(rootNodeName=root_name)
        robot.handle = {"viz": viz, "root": root_name, "owner": owner, "visual_model": visual_model}
        self._roots.append(root_name)

    def set_state(self, robot: Robot, q_model: np.ndarray, base_pose: np.ndarray) -> None:
        handle = robot.handle
        handle["viz"].display(np.asarray(q_model, dtype=float))
        self.vis[handle["root"]].set_transform(np.asarray(base_pose, dtype=float))

    def set_colors(self, robot: Robot, colors: dict[str, RGBA], base_color: RGBA) -> None:
        handle = robot.handle
        by_index = [colors.get(c, base_color) for c in robot.spec["coordinates"]["joint_positions"]]
        for geom, owner in zip(handle["visual_model"].geometryObjects, handle["owner"]):
            rgba = base_color if owner < 0 else by_index[owner]
            geom.meshColor = np.array(rgba, dtype=float)
            geom.overrideMaterial = True
        handle["viz"].loadViewerModel(rootNodeName=handle["root"])
        self.vis[handle["root"]].set_transform(robot.base_pose)
        handle["viz"].display(robot.ref.set_joints(robot.ref.nominal, robot.q_js))

    # -- decorations ---------------------------------------------------------------------------------------------
    def _node(self, kind: str) -> Any:
        self._count += 1
        return self.vis[f"decor/{kind}_{self._count}"]

    def draw_arrow(self, origin: np.ndarray, vector: np.ndarray, rgba: RGBA, radius: float) -> None:
        length = float(np.linalg.norm(vector))
        head = min(0.3 * length, 4.0 * radius)
        R = _rotation_y_to(vector)
        direction = vector / length
        node, material = self._node("arrow"), _material(rgba)
        node["shaft"].set_object(mg.Cylinder(length - head, radius, radius), material)
        node["shaft"].set_transform(_transform(origin + direction * (length - head) / 2, R))
        node["head"].set_object(mg.Cylinder(head, 0.0, 2.0 * radius), material)  # cone: radiusTop=0
        node["head"].set_transform(_transform(origin + direction * (length - head / 2), R))

    def draw_sphere(self, position: np.ndarray, radius: float, rgba: RGBA) -> None:
        node = self._node("sphere")
        node.set_object(mg.Sphere(radius), _material(rgba))
        node.set_transform(mtf.translation_matrix(position))

    def draw_box(self, position: np.ndarray, rotation: np.ndarray, half_extents: np.ndarray, rgba: RGBA) -> None:
        node = self._node("box")
        node.set_object(mg.Box(2.0 * np.asarray(half_extents)), _material(rgba))
        node.set_transform(_transform(np.asarray(position), np.asarray(rotation)))

    # -- rendering -----------------------------------------------------------------------------------------------
    def _open_browser(self) -> None:
        if not self._opened:
            self.vis.open()
            self.vis.wait()  # blocks until the browser tab connects
            self._opened = True

    def _set_camera(self, camera: CameraSpec) -> None:
        """Pose the default camera. Its frame has +y as viewing direction and +z up; the viewer orbits about the origin."""
        position, forward, up = orbit_camera_pose(camera)
        self.vis["/Cameras/default"].set_transform(_transform(position, np.column_stack((np.cross(forward, up), forward, up))))
        self.vis["/Cameras/default/rotated/<object>"].set_property("fov", camera.fov)

    def render(self, camera: CameraSpec) -> np.ndarray:
        """Capture the browser canvas (its size is the window's; it is resampled to the requested size)."""
        self._open_browser()
        self._set_camera(camera)
        time.sleep(0.5)  # let the browser apply the camera before the canvas is captured
        image = self.vis.get_image()
        if image.size != (camera.width, camera.height):
            image = image.resize((camera.width, camera.height))
        return np.asarray(image.convert("RGB")).copy()

    def run_interactive(self, camera: CameraSpec) -> None:
        self._set_camera(camera)
        self.vis.open()
        print(f"Meshcat viewer at {self.vis.url()} (Ctrl+C to quit)")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass

    def close(self) -> None:
        self.vis.close()
