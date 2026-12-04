"""
FileShape._resample must interpolate the field, not its phase column.

A vendor phase column is wrapped to [0, 360) and an amplitude-modulated file
encodes negative lobes as 0/180-degree steps. A cubic spline through the
phase column itself sweeps through every phase at a 359 -> 1 wrap and turns a
sign change through 90 degrees; interpolating the complex sample avoids
both. These tests need no vendor files: they build file-style columns from
PULSIM's own analytic shapes.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PULSIM.rf_shape import RFShape, FileShape


def _file_columns(envelope):
    """[amplitude, phase in degrees] as a vendor file stores them: the envelope
    is amplitude * exp(-i * phase), the phase wrapped to [0, 360)."""
    return np.stack([np.abs(envelope), (-np.degrees(np.angle(envelope))) % 360.0], axis=1)


def _complex(xy):
    return xy[:, 0] * np.exp(-1j * np.deg2rad(xy[:, 1]))


def test_a_wrapped_phase_ramp_stays_a_ramp():
    n = 200
    phase = np.cumsum(np.full(n, 7.3)) % 360.0           # crosses 360 -> 0 several times
    xy = np.stack([np.full(n, 100.0), phase], axis=1)
    out = FileShape._resample(xy, 1.0, 1000)
    steps = np.angle(np.exp(1j * np.deg2rad(np.diff(out[:, 1]))))
    assert np.degrees(np.abs(steps)).max() < 2.0          # 7.3 deg per input step, ~1.5 per output step
    # the amplitude dips by ~1e-5 between samples: the spline of a turning
    # phasor is not exactly on the circle, and the smaller the phase step the
    # smaller the dip
    np.testing.assert_allclose(out[:, 0], 100.0, rtol=1e-4)


@pytest.mark.parametrize("name", ["hypsec", "eburp2", "reburp"])
def test_resampling_reproduces_the_analytic_shape(name):
    """256 file points resampled to 1000 match the shape built at 1000 points:
    hypsec (wrapped phase sweep), eburp2 and reburp (0/180 steps)."""
    coarse = RFShape.create(name, duration=1.0, points=256)
    fine = RFShape.create(name, duration=1.0, points=1000)
    z = _complex(FileShape._resample(_file_columns(coarse.envelope()), 1.0, 1000))
    ref = fine.envelope()
    err = np.abs(z / np.abs(z).max() - ref / np.abs(ref).max()).max()
    assert err < 1e-3