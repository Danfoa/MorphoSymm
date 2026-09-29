"""Check that each symmetry transformation's Euclidean action matches the axes convention of a model.

URDF/MJCF files disagree on which axis points forward or sideways (x forward / y left is common, but not universal).
The catalogue therefore declares the reflection normal / rotation axis per robot. This check tests the declared
action against the model's geometry: at the nominal pose, the joint frame of every link must be the image, under the
action, of the joint frame of the link it is permuted with. All coordinate-axis alternatives are scored so that a
wrongly declared axis is reported together with the axis that fits the model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from morpho_symm.catalogue import load_robot_spec, load_symmetry_spec
from morpho_symm.representations import _compile_config, _spatial_generator
from morpho_symm.validation.backends import BACKENDS

__all__ = ["AxisCheck", "check_euclidean_axes"]


@dataclass(frozen=True)
class AxisCheck:
    robot: str
    transformation: str
    declared: str
    best: str
    residual_mm: dict[str, float]  # per candidate (RMS distance between frame origins and their images)
    ok: bool  # the declared action is the best-fitting candidate
    exact: bool  # ... and it maps the model's joint frames onto each other to within the tolerance
    ambiguous: bool  # more than one candidate fits equally well (e.g. a single arm whose frames lie on both planes)

    def __str__(self) -> str:
        table = ", ".join(f"{k}: {v:.3g} mm" for k, v in self.residual_mm.items())
        if not self.ok:
            verdict = f"MISMATCH, the model fits {self.best} best"
        else:
            verdict = "consistent" if self.exact else "best fit, but the model's frames are not exactly mirrored"
        note = " (ambiguous: several candidates fit equally, the model's frames do not single out one)" if self.ambiguous else ""
        return f"{self.robot} `{self.transformation}`: declared {self.declared} -> {verdict}{note}. RMS frame-origin residual: {table}"


def _candidates(euclidean: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "reflection" in euclidean:
        return {f"reflection normal {axis}": {"reflection": {"normal": vec}} for axis, vec in
                (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1]))}
    angle = float(euclidean["rotation"]["angle"])
    return {f"rotation about {axis} by {sign * angle:+.3g} rad": {"rotation": {"axis": vec, "angle": sign * angle}}
            for axis, vec in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])) for sign in (1, -1)}


def _describe(euclidean: dict[str, Any]) -> str:
    if "reflection" in euclidean:
        normal = np.asarray(euclidean["reflection"]["normal"], dtype=float)
        return f"reflection normal {'xyz'[int(np.abs(normal).argmax())]}" if np.count_nonzero(normal) == 1 else f"reflection normal {normal.tolist()}"
    rotation = euclidean["rotation"]
    return f"rotation about {rotation['axis']} by {float(rotation['angle']):+.3g} rad"


def check_euclidean_axes(
    robot_id: str, *, backend: str = "simple", model: Any | None = None, tolerance_mm: float = 1.0
) -> list[AxisCheck]:
    """Score the declared Euclidean action of every symmetry transformation against the model geometry."""
    robot = robot_id.lower()
    robot_spec, symmetry = load_robot_spec(robot), load_symmetry_spec(robot)
    ref = BACKENDS[backend](robot_spec, model)
    links, _ = ref.link_inertials(ref.nominal)
    origins = np.array([link.frame_origin for link in links])
    results = []
    for name, spec in symmetry["generators"].items():
        order = 2
        if "rotation" in spec["euclidean"]:
            order = int(round(2 * np.pi / abs(float(spec["euclidean"]["rotation"]["angle"]))))
        reps, _ = _compile_config(robot_spec, f"C{order}", {name: spec})
        q_matrix = np.asarray(reps["Q_js"](reps["Q_js"].group.generators[0]), dtype=float)
        partner = np.abs(q_matrix).argmax(axis=1)
        scores = {}
        for label, candidate in _candidates(spec["euclidean"]).items():
            rot = _spatial_generator(candidate)
            scores[label] = float(np.sqrt(np.mean(np.sum((origins - origins[partner] @ rot.T) ** 2, axis=1)))) * 1e3
        declared = _describe(spec["euclidean"])
        key = declared if declared in scores else min(scores, key=scores.get)
        best = min(scores, key=scores.get)
        fits = [k for k, v in scores.items() if v <= tolerance_mm]
        exact = scores[key] <= tolerance_mm
        results.append(AxisCheck(robot, name, declared, best, scores, key == best or scores[key] <= scores[best] + 1e-9,
                                 exact, len(fits) > 1 and exact))
    return results
