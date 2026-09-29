"""Static rendering through the simulator-agnostic visualization layer (MuJoCo offscreen)."""

import numpy as np
import pytest

from morpho_symm.utils.backend import visualization as viz


def _scene():
    try:
        return viz.create_scene("mujoco")
    except Exception as error:  # pragma: no cover - no GL
        pytest.skip(f"MuJoCo rendering unavailable: {error}")


def test_symmetric_copies_render_and_differ_from_empty_scene():
    scene = _scene()
    try:
        robot = viz.load_robot(scene, "anymal_b")
    except Exception as error:  # robot_descriptions unavailable offline
        pytest.skip(str(error))
    viz.tint_robot(scene, robot)
    camera = viz.CameraSpec(distance=4.0, target=(0, 0, 0.3), width=120, height=120)
    empty = viz.render_view(scene, camera)
    copy = viz.spawn_robot_copy(scene, robot)
    viz.set_robot_state(scene, copy, np.zeros(12), np.array([[1, 0, 0, 0.0], [0, 1, 0, 1.0], [0, 0, 1, 0.5], [0, 0, 0, 1]]))
    viz.draw_floor(scene, half_size=2.0)
    image = viz.render_view(scene, camera)
    assert image.shape == (120, 120, 3) and image.dtype == np.uint8
    assert not np.array_equal(image, empty)
    assert (image == 255).all(axis=-1).any(), "white background expected"


def test_center_of_mass_follows_base_pose():
    scene = _scene()
    try:
        robot = viz.load_robot(scene, "anymal_b")
    except Exception as error:
        pytest.skip(str(error))
    viz.set_robot_state(scene, robot, np.zeros(12), np.eye(4))
    com0 = viz.get_center_of_mass(robot)
    shift = np.eye(4)
    shift[:3, 3] = (1.0, -2.0, 0.5)
    viz.set_robot_state(scene, robot, np.zeros(12), shift)
    assert np.allclose(viz.get_center_of_mass(robot), com0 + (1.0, -2.0, 0.5))
    assert len(viz.get_contact_candidates(robot)) == 4
