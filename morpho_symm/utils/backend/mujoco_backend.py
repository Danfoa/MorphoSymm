"""MuJoCo static renderer: several posed copies of one model plus decorations in a single offscreen image.

Visual logic (arrow/sphere decorations, tinting of symmetric limbs, soft headlight, white background) follows
gym-quadruped's ``gym_quadruped/utils/mujoco/visual.py``. The simulation is never stepped.
"""

from __future__ import annotations

import time
from typing import Any

import mujoco
import numpy as np

from morpho_symm.utils.backend.base import RGBA, CameraSpec, RenderBackend, Robot, orbit_camera_pose
from morpho_symm.validation.backends import load_mujoco_reference

_MAX_GEOM = 20000


def _rotation_z_to(vector: np.ndarray) -> np.ndarray:
    """Rotation matrix whose z axis is the direction of ``vector``."""
    z = vector / np.linalg.norm(vector)
    helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = helper - np.dot(helper, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z))


class MujocoBackend(RenderBackend):
    name = "mujoco"

    def __init__(self, gui: bool = False, **sim_kwargs: Any) -> None:
        super().__init__(gui, **sim_kwargs)
        self.model: mujoco.MjModel | None = None
        self.robots: list[Robot] = []
        self.decor: list[tuple[str, tuple]] = []
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

    # -- robots --------------------------------------------------------------------------------------------------
    def load_reference(self, robot_spec: dict[str, Any], model: Any | None) -> Any:
        return load_mujoco_reference(robot_spec, model)

    def add_robot(self, robot: Robot) -> None:
        model = robot.ref.native_model
        if self.model is None:
            self.model = model
            # Soft lighting, white haze and a large enough offscreen buffer.
            model.vis.headlight.ambient[:] = 0.25
            model.vis.headlight.diffuse[:] = 0.4
            model.vis.headlight.specular[:] = 0.25
            model.vis.rgba.haze[:] = 0.99
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, 4096)
            model.vis.global_.offheight = max(model.vis.global_.offheight, 4096)
        elif model is not self.model:
            raise ValueError("A MuJoCo scene renders copies of a single robot model; use spawn_robot_copy.")
        robot.handle = {
            "data": mujoco.MjData(model),
            "owner": self._geom_owner(robot),
            "colors": None,
            "base_color": None,
            "pose": np.eye(4),
        }
        self.robots.append(robot)

    def _geom_owner(self, robot: Robot) -> np.ndarray:
        """Canonical-joint index that moves each geom (-1: the base link)."""
        model = self.model
        names = robot.spec.get("models", {}).get("mujoco", {}).get("joint_names", {})
        owner_of_body = np.full(model.nbody, -1, dtype=int)
        joint_body = {
            int(model.jnt_bodyid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, names.get(c, c))]): i
            for i, c in enumerate(robot.spec["coordinates"]["joint_positions"])
        }
        for body in range(1, model.nbody):
            owner_of_body[body] = joint_body.get(body, owner_of_body[model.body_parentid[body]])
        return owner_of_body[model.geom_bodyid]

    def set_state(self, robot: Robot, q_model: np.ndarray, base_pose: np.ndarray) -> None:
        data = robot.handle["data"]
        data.qpos[:] = q_model
        mujoco.mj_kinematics(self.model, data)
        robot.handle["pose"] = np.array(base_pose, dtype=float)

    def set_colors(self, robot: Robot, colors: dict[str, RGBA], base_color: RGBA) -> None:
        robot.handle["colors"] = [colors.get(c, base_color) for c in robot.spec["coordinates"]["joint_positions"]]
        robot.handle["base_color"] = base_color

    # -- decorations ---------------------------------------------------------------------------------------------
    def draw_arrow(self, origin: np.ndarray, vector: np.ndarray, rgba: RGBA, radius: float) -> None:
        self.decor.append(("arrow", (np.asarray(origin, float), np.asarray(vector, float), rgba, radius)))

    def draw_sphere(self, position: np.ndarray, radius: float, rgba: RGBA) -> None:
        self.decor.append(("sphere", (np.asarray(position, float), radius, rgba)))

    def draw_box(self, position: np.ndarray, rotation: np.ndarray, half_extents: np.ndarray, rgba: RGBA) -> None:
        self.decor.append(("box", (np.asarray(position, float), np.asarray(rotation, float), np.asarray(half_extents, float), rgba)))

    # -- rendering -----------------------------------------------------------------------------------------------
    def _renderer(self, width: int, height: int) -> mujoco.Renderer:
        if (width, height) not in self._renderers:
            self._renderers[(width, height)] = mujoco.Renderer(self.model, height, width, max_geom=_MAX_GEOM)
        return self._renderers[(width, height)]

    def _fill_scene(self, scene: mujoco.MjvScene, option: mujoco.MjvOption) -> None:
        """Append every posed robot copy and decoration to ``scene``."""
        perturb, everything = mujoco.MjvPerturb(), mujoco.mjtCatBit.mjCAT_ALL.value
        for robot in self.robots:
            first = scene.ngeom
            mujoco.mjv_addGeoms(self.model, robot.handle["data"], option, perturb, everything, scene)
            pose, colors = robot.handle["pose"], robot.handle["colors"]
            for index in range(first, scene.ngeom):
                geom = scene.geoms[index]
                if geom.type == mujoco.mjtGeom.mjGEOM_PLANE:  # the model's own ground: we draw our floor
                    geom.rgba[3] = 0.0
                    continue
                if colors is not None and geom.objtype == mujoco.mjtObj.mjOBJ_GEOM:
                    owner = robot.handle["owner"][geom.objid]
                    color = robot.handle["base_color"] if owner < 0 else colors[owner]
                    geom.matid = -1  # drop the material so the tint shows
                    geom.rgba[:] = color
                    geom.reflectance = 0.0
                geom.pos[:] = pose[:3, :3] @ geom.pos + pose[:3, 3]
                geom.mat[:] = pose[:3, :3] @ np.asarray(geom.mat).reshape(3, 3)
        for kind, args in self.decor:
            geom = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            identity = np.eye(3).flatten()
            if kind == "sphere":
                position, radius, rgba = args
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius), position, identity, np.array(rgba))
            elif kind == "box":
                position, rotation, half, rgba = args
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_BOX, half, position, rotation.flatten(), np.array(rgba))
            else:
                origin, vector, rgba, radius = args
                mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.array([radius, radius, np.linalg.norm(vector)]),
                                    origin, _rotation_z_to(vector).flatten(), np.array(rgba))
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW, radius, origin, origin + vector)
            geom.category = mujoco.mjtCatBit.mjCAT_DECOR
            geom.segid, geom.objid = -1, -1

    def _add_backdrop_and_light(
        self, scene: mujoco.MjvScene, position: np.ndarray, forward: np.ndarray, up: np.ndarray
    ) -> None:
        """White unlit wall behind the scene (MuJoCo has no plain background color) and the overhead light of the
        gym-quadruped reference scenes."""
        wall = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        frame = np.column_stack((np.cross(up, forward), up, forward))  # wall normal along the viewing direction
        depth = 0.8 * self.model.vis.map.zfar * self.model.stat.extent  # inside the far clipping plane
        mujoco.mjv_initGeom(wall, mujoco.mjtGeom.mjGEOM_BOX, np.array([4.0 * depth, 4.0 * depth, 0.01]),
                            position + forward * depth, frame.flatten(), np.ones(4))
        wall.emission, wall.specular, wall.shininess, wall.reflectance = 1.0, 0.0, 0.0, 0.0
        wall.category, wall.segid, wall.objid = mujoco.mjtCatBit.mjCAT_DECOR, -1, -1
        light = scene.lights[scene.nlight]
        scene.nlight += 1
        light.pos[:], light.dir[:] = (0.0, 0.0, 5.0), (0.0, 0.0, -1.0)
        light.castshadow, light.headlight = 0, 0
        if hasattr(light, "type"):  # MuJoCo >= 3.3
            light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        else:
            light.directional = 1
        light.ambient[:], light.diffuse[:], light.specular[:] = 0.0, 0.6, 0.3
        light.attenuation[:], light.cutoff, light.exponent = (1.0, 0.0, 0.0), 45.0, 10.0

    def render(self, camera: CameraSpec) -> np.ndarray:
        renderer = self._renderer(camera.width, camera.height)
        option = mujoco.MjvOption()
        free = mujoco.MjvCamera()
        free.type = mujoco.mjtCamera.mjCAMERA_FREE
        free.lookat[:], free.distance = camera.target, camera.distance
        renderer.update_scene(self.robots[0].handle["data"], camera=free, scene_option=option)
        scene = renderer.scene
        scene.ngeom = 0  # keep camera, lights and flags; rebuild the geoms
        scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(camera.shadows)
        scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        self._fill_scene(scene, option)
        position, forward, up = orbit_camera_pose(camera)
        self._add_backdrop_and_light(scene, position, forward, up)
        for eye in range(2):  # explicit pose gives full control of yaw/pitch/roll
            scene.camera[eye].pos[:], scene.camera[eye].forward[:], scene.camera[eye].up[:] = position, forward, up
        image = renderer.render().copy()
        return image

    def run_interactive(self, camera: CameraSpec, max_frames: int | None = None) -> np.ndarray | None:
        """Own GLFW window rendering the very scene of ``render`` (not MuJoCo's default viewer).

        Left drag rotates, right drag pans, scroll zooms. With ``max_frames`` the loop stops after that many frames and
        the last frame is returned (used to test the window without a user).
        """
        import glfw

        if not glfw.init():
            raise RuntimeError("Could not initialise GLFW.")
        window = glfw.create_window(camera.width, camera.height, "MorphoSymm symmetry visualization", None, None)
        if window is None:
            glfw.terminate()
            raise RuntimeError("Could not create a window (is a display available?).")
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        model, option, perturb = self.model, mujoco.MjvOption(), mujoco.MjvPerturb()
        free = mujoco.MjvCamera()
        free.type = mujoco.mjtCamera.mjCAMERA_FREE
        free.lookat[:], free.distance, free.azimuth, free.elevation = camera.target, camera.distance, camera.yaw + 90.0, camera.pitch
        scene = mujoco.MjvScene(model, maxgeom=_MAX_GEOM)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        state = {"left": False, "right": False, "x": 0.0, "y": 0.0}

        def on_button(win, button, action, mods):
            state["left"] = glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS
            state["right"] = glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS
            state["x"], state["y"] = glfw.get_cursor_pos(win)

        def on_move(win, x, y):
            dx, dy = x - state["x"], y - state["y"]
            state["x"], state["y"] = x, y
            _, height = glfw.get_window_size(win)
            if state["left"]:
                mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ROTATE_H, dx / height, dy / height, scene, free)
            elif state["right"]:
                mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_MOVE_H, dx / height, dy / height, scene, free)

        def on_scroll(win, dx, dy):
            mujoco.mjv_moveCamera(model, mujoco.mjtMouse.mjMOUSE_ZOOM, 0.0, -0.05 * dy, scene, free)

        glfw.set_mouse_button_callback(window, on_button)
        glfw.set_cursor_pos_callback(window, on_move)
        glfw.set_scroll_callback(window, on_scroll)
        first, frame, image = self.robots[0].handle["data"], 0, None
        try:
            while not glfw.window_should_close(window) and (max_frames is None or frame < max_frames):
                width, height = glfw.get_framebuffer_size(window)
                viewport = mujoco.MjrRect(0, 0, width, height)
                mujoco.mjv_updateScene(model, first, option, perturb, free, mujoco.mjtCatBit.mjCAT_ALL.value, scene)
                scene.ngeom = 0
                scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                self._fill_scene(scene, option)
                self._add_backdrop_and_light(scene, scene.camera[0].pos.copy(), scene.camera[0].forward.copy(), scene.camera[0].up.copy())
                mujoco.mjr_render(viewport, scene, context)
                if max_frames is not None and frame == max_frames - 1:
                    image = np.empty((height, width, 3), dtype=np.uint8)
                    mujoco.mjr_readPixels(image, None, viewport, context)
                    image = image[::-1]
                glfw.swap_buffers(window)
                glfw.poll_events()
                frame += 1
        finally:
            context.free()
            glfw.destroy_window(window)
            glfw.terminate()
        return image

    def close(self) -> None:
        self._renderers.clear()
