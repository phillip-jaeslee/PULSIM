"""
Tests for SpinSystem's two ways of giving offsets: offsets= in rad/ms (the
original interface, unchanged) and offsets_khz= in kHz, the unit the Bloch
engine uses (PHYSICS_SPECIFICATION.md Section 10.2).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PULSIM.spin_operators import Ix, Iy, Iz
from PULSIM.spin_system import SpinSystem, gyro_ratio
from PULSIM.liouville import ShapePulseSegment, LiouvilleSequence
from PULSIM.rf_shape import RFShape
from PULSIM.backend import NumpyBackend
from PULSIM.pulse_oo import Pulse


def test_offsets_khz_is_two_pi_times_offsets():
    a = SpinSystem(['H', '13C'], offsets_khz=[1.0, -0.25])
    b = SpinSystem(['H', '13C'], offsets=[2 * np.pi * 1.0, 2 * np.pi * -0.25])
    np.testing.assert_allclose(a.offsets, b.offsets, rtol=0, atol=1e-15)


def test_offsets_khz_matches_the_bloch_engine():
    """The same offsets in kHz give the same result in both engines, with no
    conversion by hand -- the guard Section 10.11 said was missing."""
    df = np.array([0.0, 1.0, 3.0])
    shape = RFShape.create("hard", duration=1.0, points=500)
    pulse = Pulse(shape, np.pi / 2, axis="x", backend=NumpyBackend(Gamma=gyro_ratio('H')))

    M0 = np.zeros((3, len(df)))
    M0[2, :] = 1.0
    M_bloch = pulse.apply(M0, df)

    for f, d in enumerate(df):
        ss = SpinSystem(['H'], offsets_khz=[d])
        sigma = LiouvilleSequence([ShapePulseSegment(pulse)], ss).propagate(Iz())
        M = [np.trace(sigma @ A).real / np.trace(A @ A).real for A in (Ix(), Iy(), Iz())]
        np.testing.assert_allclose(M, M_bloch[:, f], atol=1e-9)


def test_offsets_and_offsets_khz_together_raise():
    with pytest.raises(ValueError):
        SpinSystem(['H'], offsets=[0.0], offsets_khz=[0.0])


def test_no_offsets_at_all_raises():
    with pytest.raises(ValueError):
        SpinSystem(['H'])


def test_positional_offsets_are_unchanged():
    ss = SpinSystem(['H', 'H'], [1.5, -2.0], {(0, 1): 7.0})
    assert ss.offsets == [1.5, -2.0]
    assert ss.couplings == {(0, 1): 7.0}


def test_a_pair_given_in_both_orders_raises():
    with pytest.raises(ValueError):
        SpinSystem(['H', '13C'], offsets_khz=[0.0, 0.0],
                   couplings={(0, 1): 140.0, (1, 0): 140.0})


def test_a_spin_coupled_to_itself_raises():
    with pytest.raises(ValueError):
        SpinSystem(['H', 'H'], offsets_khz=[0.0, 0.0], couplings={(0, 0): 7.0})


def test_a_coupling_to_a_missing_spin_raises():
    with pytest.raises(ValueError):
        SpinSystem(['H', 'H'], offsets_khz=[0.0, 0.0], couplings={(0, 2): 7.0})