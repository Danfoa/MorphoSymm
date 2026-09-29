# Morphological Symmetries - _MorphoSymm_

[![PyPI version](https://img.shields.io/pypi/v/morpho-symm.svg)](https://pypi.org/project/morpho-symm/) [![Python Version](https://img.shields.io/badge/python-3.8%20--%203.12-blue)](https://github.com/Danfoa/MorphoSymm/actions/workflows/tests.yaml)


The Morphological Symmetries (MorphoSymm) repository offers a comprehensive toolkit for the detection, analysis, and exploitation of morphological symmetries in the modeling and control of robotic systems. These symmetries are a common characteristic of both biological and artificial locomotion systems, including legged, swimming, and flying animals, robots, and virtual characters. Essentially, a morphological symmetry is a transformation that connects two equivalent states under the governing dynamics, meaning two states that will evolve identically when influenced by equivalent moving forces. For example, consider these two motion trajectories from the mini-cheetah quadruped robot, which are related by a symmetry transformation.

<p align="center">
  <img src="docs/static/dynamic_animations/mini-cheetah-dynamic_symmetries_forces.gif" width="40%" />
</p>

These symmetries carry significant implications. Notably, they offer a valuable geometric bias, since by modeling and controlling the dynamics of one state, we can effectively identify and control the dynamics of all its symmetric counterparts (see [our RSS-2023 paper](https://danfoa.github.io/MorphoSymm/) and [IJRR-2024 Journal](https://arxiv.org/abs/2402.15552) for details).


<p align="center">
  <img src="docs/static/dynamic_animations/mini-cheetah_animation_C2xC2xC2.gif" width="100%" />
</p>


## Load robot representations without a simulator

The representations API returns a dictionary and does not load a robot model:

```python
from morpho_symm import load_robot_symmetry

robot_reps = load_robot_symmetry("solo", group="K4")
rho_q = robot_reps["Q_js"]
rho_v = robot_reps["TqQ_js"]
```

Each robot has one `robot.yaml` (canonical joint order, branches, per-model joint offsets and sources) and one `symmetry.yaml` declaring its *full* group through named generators, plus named `subgroups`. Subgroups are selected through the API instead of duplicating configs:

```python
load_robot_symmetry("solo")                                   # full group, C2xC2xC2
load_robot_symmetry("solo", group="K4")                       # named subgroup
load_robot_symmetry("solo", group="C2_transversal")           # another named subgroup
load_robot_symmetry("solo", generators=["sagittal", "frontal"])  # any subset of generators
```

Each generator gives an ordered list of source branch-instance labels and an ordered list of signed source DoF labels. Output labels follow the canonical target order; a leading `-` negates that coordinate. For example, Solo's sagittal generator uses:

```yaml
kinematic_branches:
  legs:
    instances: [FR, HR, FL, HL]
    dofs: [-HAA, HFE, KFE]
```

This compiles the branch permutation and local signed DoF map into the robot-wide joint-space representation. To use another array order, pass `joint_space_order=[...]` to `load_robot_symmetry`; it must contain every canonical joint name exactly once.

Physics validation uses the unmodified models from `robot_descriptions` (URDF for the `simple`/Pinocchio backend, MJCF for `mujoco`), or a model you provide: `validate_kinetic_energy_invariance("anymal_c", "K4", backend="mujoco", model=my_mjmodel)`. Robots without an MJCF in `robot_descriptions` (Solo, Mini Cheetah) skip the MuJoCo check unless you pass a `model`. Run `pytest tests/test_kinetic_energy.py`. Some reference models have inertial data that is not exactly symmetric; their measured tolerance is documented next to the model in `robot.yaml` (`validation_rtol`).

The legacy robot loading API remains available for workflows that also need a model.

## Visualize symmetry transformations

`morpho_symm/robot_symmetry_visualization.py` draws, for every element of a robot's symmetry group, a copy of the robot in the symmetric configuration together with the symmetric CoM momentum (polar and axial vectors), contact forces and contact surfaces, the mirror planes and rotation axes of the group, and a grid floor. The script only calls `morpho_symm.utils.backend.visualization` and the robot representations: it never touches a simulator object, and the simulator is used as a static renderer (nothing is stepped).

```bash
python -m morpho_symm.robot_symmetry_visualization --robot anymal_c --group K4 --backend mujoco   # one still image
python -m morpho_symm.robot_symmetry_visualization --robot go2 --make-gif                        # orbiting GIF
python -m morpho_symm.robot_symmetry_visualization --robot g1 --gui                              # interactive viewer
```

The MuJoCo backend renders robots that have an MJCF in `robot_descriptions` (e.g. ANYmal B/C, Go1/Go2, A1, Aliengo, G1, iiwa, UR5/UR10, Tiago). The `simple` (Pinocchio) renderer is not implemented yet.
