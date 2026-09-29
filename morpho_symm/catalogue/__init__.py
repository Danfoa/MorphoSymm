"""YAML-backed robot and symmetry catalogue.

Each robot has one ``robot.yaml`` (coordinates, branches, model sources) and one
``symmetry.yaml`` declaring its *full* symmetry group through named generators plus
optional named ``subgroups`` (lists of generator names). Subgroups are selected
through the API rather than by duplicating configuration files.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

CATALOGUE_PATH = Path(__file__).parent

_ELEMENTARY_LABELS = {1: "C2", 2: "K4", 3: "C2xC2xC2"}


def _load_yaml(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def load_robot_spec(robot_id: str) -> dict[str, Any] | None:
    """Load a robot's canonical coordinate and model declaration, if present."""
    return _load_yaml(CATALOGUE_PATH / robot_id / "robot.yaml")


def load_symmetry_spec(robot_id: str) -> dict[str, Any] | None:
    """Load a robot's full symmetry specification, if present."""
    return _load_yaml(CATALOGUE_PATH / robot_id / "symmetry.yaml")


def commented_generators(robot_id: str) -> dict[str, Any]:
    """Read back generators left commented out in a robot's ``symmetry.yaml``.

    Generators that violate kinetic-energy invariance are commented out (not deleted) so they can be
    diagnosed and re-enabled: ``# <name>:`` followed by ``#   <indented body>`` lines.
    """
    path = CATALOGUE_PATH / robot_id / "symmetry.yaml"
    blocks: dict[str, list[str]] = {}
    current = None
    for line in path.read_text(encoding="utf-8").splitlines():
        header = re.fullmatch(r"  # (\w+):", line)
        if header:
            current = blocks.setdefault(header.group(1), [])
        elif current is not None and line.startswith("  #   "):
            current.append(line[4:])
        else:
            current = None
    return {name: yaml.safe_load("\n".join(lines)) for name, lines in blocks.items() if lines}


def resolve_subgroup(
    spec: Mapping[str, Any], group: str | None = None, generators: Sequence[str] | None = None
) -> tuple[str, dict[str, Any]]:
    """Select the group label and generator specifications for a (sub)group.

    ``group=None`` selects the full group; ``group="K4"`` a named subgroup declared under
    ``subgroups``; ``generators=[...]`` an explicit subset of generator names.
    """
    available = spec["generators"]
    if not available:
        raise ValueError(
            "No validated symmetry for this robot: every generator in its symmetry.yaml is commented out because "
            "it violates kinetic-energy invariance on the reference model."
        )
    if group is not None and generators is not None:
        raise ValueError("Use only one of `group` or `generators`.")
    if generators is not None:
        names = list(generators)
        label = spec["group"] if set(names) == set(available) else _ELEMENTARY_LABELS.get(len(names))
        if label is None:
            raise ValueError("Explicit generator selection supports 1 to 3 generators.")
    elif group is None or group.lower() == str(spec["group"]).lower():
        names, label = list(available), spec["group"]
    else:
        subgroups = {key.lower(): (key, value) for key, value in spec.get("subgroups", {}).items()}
        if group.lower() not in subgroups:
            options = [spec["group"], *spec.get("subgroups", {})]
            raise ValueError(f"Unknown group {group!r}; available: {options}.")
        key, names = subgroups[group.lower()]
        label = key.split("_")[0]
    unknown = [name for name in names if name not in available]
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"Invalid generator selection {names}; available: {list(available)}.")
    return label, {name: available[name] for name in names}


def all_catalogue_symmetries() -> tuple[tuple[str, str], ...]:
    """Return every (robot, group) pair: the full group and each declared subgroup."""
    pairs = []
    for path in sorted(CATALOGUE_PATH.glob("*/symmetry.yaml")):
        spec = _load_yaml(path)
        if not spec.get("generators"):
            continue
        pairs.append((path.parent.name, str(spec["group"])))
        pairs.extend((path.parent.name, name) for name in spec.get("subgroups", {}))
    return tuple(pairs)
