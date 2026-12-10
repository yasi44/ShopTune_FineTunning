"""Tests for deterministic seed setup.

Inputs:
    A fixed integer seed and optional NumPy availability.

Outputs:
    Assertions confirming Python and NumPy random generators are seeded.
"""

import random

import pytest

from shoptune.utils.seed import set_seed


def test_set_seed_reproduces_python_and_numpy_random_values(capsys):
    """Verify repeated seeded runs produce identical RNG values.

    Args:
        capsys: pytest capture fixture for emitted log records.

    Returns:
        None.

    Raises:
        AssertionError: If RNG values differ after resetting to the same seed.

    Example:
        See test implementation.
    """
    np = pytest.importorskip("numpy")

    set_seed(123, "INFO")
    python_first = random.random()
    numpy_first = np.random.random()

    set_seed(123, "INFO")
    python_second = random.random()
    numpy_second = np.random.random()

    assert python_first == python_second
    assert numpy_first == numpy_second
    assert "random_seed_set" in capsys.readouterr().err
