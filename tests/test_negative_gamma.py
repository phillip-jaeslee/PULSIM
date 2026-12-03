"""
Sense of rotation for nuclei with negative gyromagnetic ratio.

PULSIM follows the convention of Levitt's Spin Dynamics: the nutation
frequency is positive for every nucleus, so a pulse of a given phase turns
the magnetization the same way whatever the sign of gamma. The sign of gamma
is absorbed into the rotating-frame reference phase, which is why a
calibrated pulse on 15N carries a negative B1 (PHYSICS_SPECIFICATION.md
Section 1.10, item 5, and Section 10.5).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PULSIM.spin_operators import SpinOperators
from PULSIM.spin_system import SpinSystem, gyro_ratio
from PULSIM.liouville import IdealPulse, ShapePulseSegment, LiouvilleSequence
from PULSIM.rf_shape import RFShape
from PULSIM.backend import NumpyBackend
from PULSIM.pulse_oo import Pulse

# Iz after a 90-degree pulse of each phase (Section 1.8, items 1 and 2)
EXPECTED = {"x": (0.0, -1.0, 0.0), "y": (1.0, 0.0, 0.0)}
NUCLEI = ["H", "13C", "15N"]


def _pulse(nucleus, axis):
    shape = RFShape.create("hard", duration=0.01, points=10)
    return Pulse(shape, np.pi / 2, axis=axis, backend=NumpyBackend(Gamma=gyro_ratio(nucleus)))


@pytest.mark.parametrize("nucleus", NUCLEI)
def test_calibrated_nutation_rate_is_positive(nucleus):
    pulse = _pulse(nucleus, "x")
    assert pulse.nu1_max > 0
    assert gyro_ratio(nucleus) * pulse.b1_max > 0
    if gyro_ratio(nucleus) < 0:
        assert pulse.b1_max < 0


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("nucleus", NUCLEI)
def test_bloch_engine_turns_the_same_way(nucleus, axis):
    M0 = np.array([[0.0], [0.0], [1.0]])
    M = _pulse(nucleus, axis).apply(M0, np.array([0.0]))[:, 0]
    np.testing.assert_allclose(M, EXPECTED[axis], atol=1e-9)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("nucleus", NUCLEI)
def test_density_matrix_shaped_pulse_turns_the_same_way(nucleus, axis):
    ss = SpinSystem([nucleus], offsets_khz=[0.0])
    ops = SpinOperators(ss)
    sigma = LiouvilleSequence([ShapePulseSegment(_pulse(nucleus, axis))], ss).propagate(ops["Iz"])
    M = [ops.expectation(sigma, name) for name in ("Ix", "Iy", "Iz")]
    np.testing.assert_allclose(M, EXPECTED[axis], atol=1e-9)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("nucleus", NUCLEI)
def test_ideal_pulse_turns_the_same_way(nucleus, axis):
    ss = SpinSystem([nucleus], offsets_khz=[0.0])
    ops = SpinOperators(ss)
    seq = LiouvilleSequence([IdealPulse(np.pi / 2, axis, channel=nucleus)], ss)
    sigma = seq.propagate(ops["Iz"])
    M = [ops.expectation(sigma, name) for name in ("Ix", "Iy", "Iz")]
    np.testing.assert_allclose(M, EXPECTED[axis], atol=1e-9)