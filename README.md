# PULSIM: PULse SIMulator
> Shaped RF pulses and pulse sequences, simulated with the Bloch equations (single spin) and the density matrix (coupled spins)

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=Python&logoColor=white"/> <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white"/> [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24551760.svg)](https://doi.org/10.5281/zenodo.24551760)

Try it in the browser, no installation:

| Notebook | Open |
|---|---|
| **PULSIM_colab** — single-spin (Bloch) and multiple-spin (density-matrix) simulators | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phillip-jaeslee/PULSIM/blob/main/PULSIM_colab.ipynb) |
| **PULSIM_extension** — water suppression, Bloch–Siegert shift, relaxation-dependent delays, coherence selection with gradients | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phillip-jaeslee/PULSIM/blob/main/PULSIM_extension.ipynb) |


## Colab notebook

[`PULSIM_colab.ipynb`](https://github.com/phillip-jaeslee/PULSIM/blob/main/PULSIM_colab.ipynb) is two interactive simulators. Open it
with its badge above, choose `Runtime` → `Run all`, pick a figure and press **Run**.
Every run first draws the pulse sequence it simulates, then the result.

**Single spin — Bloch simulator.** A train of hard pulses, shaped pulses and
delays, built row by row (any of PULSIM's shapes, or a Bruker or Varian shape
file).

| Figure | Shows |
|---|---|
| Excitation profile | Mx, My, Mz, \|Mxy\| against offset, with the RF amplitude and phase; optionally the phase of Mxy and its slope at the carrier |
| Profile vs time | The profile building up during the pulse: time–offset maps, and a player with the profile beside the RF amplitude and phase played so far |
| Single offset vs time | Mx, My, Mz at one offset against time, one panel each |
| 3D Bloch sphere | Isochromats on the Bloch sphere after each pulse, with an optional animation |

**Multiple spins — density-matrix simulator.** Up to three weakly coupled spins,
starting from a preset — INEPT, refocused INEPT (separate delays Δ1 and Δ2),
Shaped INEPT (¹H–¹⁵N, E-BURP-2), Hahn echo, BIRD — or *Build your own*, then edited row by row (ideal pulses,
delays, shaped pulses).

| Figure | Shows |
|---|---|
| Product operators | Tr(σA)/Tr(A²) for the operators you name, at one offset |
| Excitation profile | The same read-out against one spin's offset |
| Profile vs time | That profile at every step of the sequence, with the browser player |
| Single offset vs time | Each read-out operator against time at one offset, one panel each |
| Delay optimization | The read-out against a delay, with the best delay of each curve and the reference value (e.g. Δ = 1/(4J) for INEPT) |
| 3D Bloch sphere | One spin's vector (⟨Ix⟩, ⟨Iy⟩, ⟨Iz⟩) through the sequence |

Common to both:

* **Default** (single spin) and **Reload preset** (multiple spins) restore the
  starting example; in the single-spin widget each figure has its own defaults.
* **TR** on a shaped-pulse row plays that shape time-reversed (e.g. a flip-back
  E-BURP).
* **show** (single spin) picks which of Mx, My, Mz, \|Mxy\| are drawn.
* **figures** saves every figure of the run as PNG (300 dpi), PDF (one
  multi-page file) or SVG; **save** writes an animation or the time player as
  GIF or interactive HTML. Both download straight to your computer in Colab.
* The profile-vs-time player runs in the browser: the data is sent once, so
  dragging and Play redraw instantly instead of calling back into Python.

## Extension notebook

[`PULSIM_extension.ipynb`](https://github.com/phillip-jaeslee/PULSIM/blob/main/PULSIM_extension.ipynb) runs on its own, with the same
layout: a preset, a row table, and **Run**. Its inputs are those of a real
experiment: B0 (¹H MHz), chemical shifts in ppm, and a frequency for each pulse.

| Module | Presets | Figures |
|---|---|---|
| Water suppression | Jump-return 1-1, Binomial (any order), WATERGATE 3-9-19 | Excitation profile against ¹H shift |
| Bloch–Siegert shift | C′ Q3 180° (carrier on Cα / on C′), Cα Q3 180° (carrier on C′) | Phase vs shift, Compensation |
| Relaxation-dependent delays | INEPT (¹H–¹⁵N, ¹H–¹³C), Shaped INEPT, Refocused INEPT | Delay optimization, Optimum vs T₂, Product operators |
| Coherence selection with gradients | Gradient echo, Echo/antiecho (¹H–¹⁵N, ¹H–¹³C), SE-HSQC element (φ = ±x), Double-quantum filter | Product operators, Coherence pathways, Thin discs, Gradient ratio |

## Installation

PULSIM is installed from its repository, not from PyPI — the name `pulsim`
on PyPI belongs to an unrelated circuit simulator, so `pip install pulsim`
installs the wrong package.

```sh
git clone https://github.com/phillip-jaeslee/PULSIM
cd PULSIM
pip install .            # numpy + scipy: all of the physics
pip install ".[viz]"     # + matplotlib, for figures, animations and the tutorials
pip install ".[all]"     # + every optional extra
```

or without cloning: `pip install "PULSIM @ git+https://github.com/phillip-jaeslee/PULSIM"`.

| Extra | Adds | For |
|---|---|---|
| `viz` | matplotlib, ipywidgets | `PULSIM.visualization`, `PULSIM.sequence_figure`, the tutorials |
| `file` | pandas | `CompositeCSVShape` |
| `parallel` | joblib | `parallel_map` |
| `torch` | torch | `TorchBackend` (experimental, see below) |

## Backends

`Pulse.apply` hands the RF to a backend. **`NumpyBackend` is the default and the
reference**: double precision, checked to about 1e-14 against an independent
Rodrigues rotation, and the only backend with relaxation.

`TorchBackend` is **experimental**:

* it computes in float32, so it agrees with the NumPy path to about 1e-6, not
  1e-14;
* every RF step copies the magnetization to the device and back, so any speed-up
  can only come from a GPU, and none has been measured yet;
* it has no relaxation — passing `T1` or `T2` raises.

It needs the `torch` extra (`pip install ".[torch]"` from a clone). Nothing
else in PULSIM uses torch.

## Relaxation

By default PULSIM propagates pure rotations. Relaxation is opt-in, through the
backend:

```python
import numpy as np
import PULSIM

GAMMA = 42.577                      # kHz/mT, reduced gyromagnetic ratio (gamma/2pi)
shape = PULSIM.RFShape.create("gausscasq5", duration=2.0, points=1000)

backend = PULSIM.NumpyBackend(Gamma=GAMMA, T1=900.0, T2=100.0)     # ms
pulse   = PULSIM.Pulse(shape, flip=np.pi / 2, axis="x", backend=backend)

M = pulse.apply(np.array([[0.0], [0.0], [1.0]]), np.array([0.0]))

```

For this 2 ms 90 degree pulse, `|Mxy|` comes out 0.9874 instead of 1.0000: about
1.3% of transverse signal lost to T2 during the pulse itself.

* `T1`, `T2` are in **ms**. `None` (the default) means infinite, i.e. no
  relaxation. Zero or negative raises `ValueError` — zero is not shorthand for
  instantaneous.
* `M0` is the equilibrium `Mz`, default 1.0.
* Leaving both `T1` and `T2` unset takes an early return into the pure-rotation
  path, so results computed before relaxation existed do not shift by a single
  bit.
* During a pulse, propagation is Strang-split: second-order accurate in the
  time step, not exact. `PULSIM.affine_propagate` is the exact constant-field
  propagator, kept as the reference implementation and used to test the
  splitting's convergence.
* `TorchBackend` does **not** implement relaxation. Passing `T1` or `T2` to it
  raises `NotImplementedError` rather than discarding them silently.

Relaxation is available on the density-matrix side too, through a `Relaxation`
object rather than the backend:

```python
seq = PULSIM.LiouvilleSequence(segments, spin_system,
                               relaxation=PULSIM.Relaxation(T1=500.0, T2=60.0))
```

* `T1`, `T2` are in **ms**, one value for every spin or one per spin. `None`
  means infinite. With no `Relaxation` attached, propagation is bit for bit
  what it was before relaxation existed.
* Each product operator decays at a rate built from its factors — 1/T2 per
  transverse factor, 1/T1 per longitudinal one — so `Ix` relaxes at 1/T2 and
  `2IzSy` at 1/T1(I) + 1/T2(S). Longitudinal terms return to `sum_i M0_i Iz_i`.
* `max_step` (default 0.05 ms) subdivides long propagation steps. This is not
  optional detail: relaxation and coherent evolution do **not** commute once
  spins are coupled, because evolution moves amplitude between operators of
  different rate. A 30 ms `Delay` at J = 140 Hz taken in one step is wrong by
  ~9e-3. Equal `T1` and `T2` does not help — the two-spin rate is a sum either
  way.
* No relaxation superoperator, so no cross-relaxation and no NOE: rates are
  attached to operators, not derived from a mechanism.

Equations, sign conventions and the full list of validation requirements are in
[`docs/PHYSICS_SPECIFICATION.md`](https://github.com/phillip-jaeslee/PULSIM/blob/main/docs/PHYSICS_SPECIFICATION.md) §3.

## Gradients

A gradient is a position-dependent offset, so it needs no special propagator —
just positions in, and an average out:

```python
import numpy as np
import PULSIM
from PULSIM.gradients import gradient_offsets, uniform_positions, ensemble_average

GAMMA = 42.577                                   # kHz/mT

r  = uniform_positions(length=0.01, n_positions=64)          # 10 mm slab
df = gradient_offsets(G=[0.0, 0.0, 10.0], r=r, Gamma=GAMMA)  # 10 mT/m along z

M = np.zeros((3, 64))
M[0] = 1.0                                       # transverse, uniform

t = 1.0 / (GAMMA * 10.0 * 0.01)                  # exactly one phase twist
M = PULSIM.bloch_delay(M, t, df, GAMMA)

print(ensemble_average(M))                       # ~ [0, 0, 0]: signal gone
```

Reverse the gradient for the same duration and the signal comes back exactly —
the magnetization was never destroyed, only made invisible to the receiver.
That is the difference between physical dephasing and `ideal_spoil`, which
zeroes `Mx` and `My` outright and cannot be undone.

* `G` in **mT/m**, `r` in **m**, offsets in **kHz**. No conversion factors.
* Positions are sampled at cell midpoints, so complete dephasing cancels
  exactly rather than approximately.
* Static or piecewise-constant gradients only: one call per constant segment.
  Gradient waveforms that vary *within* a single pulse are not supported.
* No diffusion, flow, concomitant fields, or gradient nonlinearity.

See [`docs/PHYSICS_SPECIFICATION.md`](https://github.com/phillip-jaeslee/PULSIM/blob/main/docs/PHYSICS_SPECIFICATION.md) §8.

## Vendor shape files

PULSIM reads the header of a Bruker/TopSpin shape file, not just its numbers.
The examples use `wave/`, TopSpin's shape library, which is not distributed
with PULSIM: point the paths at your own TopSpin installation
(`<topspin>/exp/stan/nmr/lists/wave/`).

```python
from PULSIM.bruker import read_bruker_header

h = read_bruker_header("wave/HypSec")
print(h.exmode, h.shape_type, h.intent)   # Adiabatic Inversion adiabatic
print(h.totrot, h.bwfac)                  # 180.0 18.014
print(h.design["mu"], h.design["beta"])   # 5.92944374678314 5.29829236561048
```

`FileShape` uses this automatically: a file that declares
`##$SHAPE_EXMODE= Adiabatic` is treated as adiabatic, so the vendor decides
rather than a heuristic.

```python
from PULSIM.rf_shape import FileShape

FileShape(path="wave/HypSec",       duration=1.0).intent   # 'adiabatic'
FileShape(path="wave/Burbop-180.1", duration=0.5).intent   # None  (EXMODE=BOP)
```

* Pass `intent=` to contradict the file — including `intent=None` to clear its
  claim and force area calibration.
* An adiabatic file **cannot** be calibrated from a flip angle; a chirp has no
  meaningful pulse area. No shape file stores the adiabaticity factor Q either,
  so PULSIM never assumes one. Give it the design Q,
  `FileShape(..., q_mid=5.0)`, and the amplitude follows from the sweep rate
  measured from the file's own samples; or give the amplitude the way a
  spectrometer does, `Pulse(shape, nu1_max=<kHz>)`, in which case `realized_q`
  is `None` unless `q_mid` was given as well.
* `SHAPE_INTEGFAC` is exposed as `header.integfac` for inspection but is **not**
  used for calibration. Across the 203 files in `wave/` it agrees with PULSIM's
  own integral for fewer than half, in ways neither plausible normalization
  convention explains. See the specification before trusting it.
* 18 files carry the full ShapeTool `SHL_*` design block, reachable as
  `header.design`. For those, the file's own `beta` and `mu` agree with
  PULSIM's design relations to one part in 10^15.

See [`docs/PHYSICS_SPECIFICATION.md`](https://github.com/phillip-jaeslee/PULSIM/blob/main/docs/PHYSICS_SPECIFICATION.md) §9.

## Benchmarks

`benchmarks/` compares PULSIM with something outside it.

* `compare_topspin.py` — excitation profiles of nine pulses against NMR-Sim
  (TopSpin 4.2.0), for both the Bloch and the density-matrix simulator: within
  5×10⁻⁴ for six of them and within 0.016 for all. The NMR-Sim profiles are in
  `benchmarks/Excitation_profiles/`; the script also needs `wave/` (see
  [Vendor shape files](#vendor-shape-files)).
* `bench_numpy_vs_torch.py`, `bench_numpy_vs_torch_batching.py`,
  `bench_parallel_arrows.py` — speed of the NumPy and torch backends and of
  `parallel_map`.

## Release History

* 1.1.0
    * `SpinSystem(offsets_khz=...)`: density-matrix offsets in kHz, the unit
      of the Bloch engine; `offsets=` in rad/ms is unchanged
    * `SpinSystem` refuses a coupling pair given in both orders, a
      self-coupling and an out-of-range spin index
    * `SpinOperators.expectation` uses the general form
      Tr(A†σ)/Tr(A†A); results are unchanged for every operator it builds
    * Notebooks: the spin-system widgets of `PULSIM_colab` and
      `PULSIM_extension` now take offsets in kHz (previously rad/ms)
    * Documentation site, https://phillip-jaeslee.github.io/PULSIM/, with the
      physics specification (new Section 10, density-matrix engine) and an
      API reference
    * Sense of rotation for nuclei with negative γ fixed as a convention
      (Levitt, *Spin Dynamics*) and tested; new tests
      `tests/test_spin_system.py`, `tests/test_negative_gamma.py`

* 1.0.0
    * First public release, the version described in the accompanying
      manuscript for *J. Chem. Educ.*: the Colab notebooks `PULSIM_colab` and
      `PULSIM_extension`; the PULSIM package (Bloch and density-matrix
      simulators, shaped pulses, Bruker and Varian shape files, relaxation,
      gradients, the Bloch–Siegert phase); tutorials, tests and benchmarks

Development before 1.0.0 (versions 0.0.1–0.1.0 and the work that followed) is
kept in a private archived repository

## LICENSE

Distributed under the MIT license. See `LICENSE` for more information.
The Varian shape files in `tests/fixtures/varian/` are copied unchanged from
OpenVnmrJ (Copyright 2015 University of Oregon) and remain under the
Apache License 2.0; see the `LICENSE` file in that folder.