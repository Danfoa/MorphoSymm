"""Mandatory kinetic-energy contract for every catalogue symmetry profile and backend."""

import pytest

from morpho_symm.catalogue import all_catalogue_symmetries
from morpho_symm.validation import ModelNotAvailableError, validate_kinetic_energy_invariance


@pytest.mark.parametrize("backend", ["simple", "mujoco"])
@pytest.mark.parametrize(("robot_id", "group_id"), all_catalogue_symmetries())
def test_catalogue_kinetic_energy_is_invariant(robot_id, group_id, backend):
    """Every (sub)group of every catalogue robot must preserve kinetic energy on the reference model."""
    try:
        report = validate_kinetic_energy_invariance(robot_id, group_id, backend=backend, samples=32, seed=0)  # DEFAULT_RTOL
    except ModelNotAvailableError as error:
        pytest.skip(str(error))
    report.require_pass()
