# PULSIM Physics and Numerical Conventions

**Document status:** Sections 1–6 and 8–11 describe the implemented code; Section 7 is not yet drafted.

**Purpose:** Physics specification for PULSIM: the equations, units, signs and validation requirements the code implements, and the reference for the methods and validation sections of publications.

This document defines the physical model independently of any particular software backend. Implementations must conform to the equations, units, signs, and validation requirements stated here. Where the code and this document disagree, the disagreement is a bug to be resolved in one or the other, never a silent override.

## Document roadmap

1. **Notation, units, rotating frame, and sign conventions** — Section 1.
2. **Exact constant-field propagation without relaxation** — Section 2.
3. **Relaxation and exact affine propagation** — Section 3.
4. **RF phase, pulse calibration, offsets, and negative-gyromagnetic-ratio nuclei** — Section 4.
5. **Sampled waveforms, numerical convergence, and validation** — Section 5.
6. **Shaped and adiabatic pulses, imported formats, and model limitations** — adiabatic calibration in Section 6.
7. **Mapping of the physics to the code** — Section 7.
8. **Gradients, spatial ensembles, and spoiling** — Section 8.
9. **Vendor shape files and declared intent** — Section 9 (Bruker and Varian/Agilent).
10. **Density-matrix engine: coupled spins, weak scalar coupling, simultaneous pulses on several channels, and phenomenological relaxation of product operators** — Section 10.
11. **Bloch–Siegert phase of frequency-shifted pulses** — Section 11.
---

## 1. Notation, units, and sign conventions

### 1.1 Scope of the model

The initial reconstruction models a classical bulk magnetization vector

$$
\mathbf M(t)
=
\begin{pmatrix}
M_x(t)\\
M_y(t)\\
M_z(t)
\end{pmatrix}
$$

in a frame rotating about the laboratory $z$ axis. The validated model includes RF fields, resonance offsets, phenomenological $T_1$ and $T_2$ relaxation, and static or piecewise-constant field gradients represented as position-dependent offsets (Section 8). Chemical exchange, diffusion, flow, radiation damping, concomitant (Maxwell) fields, and gradient nonlinearity are outside the model and must be introduced later as separately validated extensions. Coupled spins cannot be described by this vector model; they are handled by the separate density-matrix engine (roadmap item 10).

### 1.2 Canonical internal units

The reference implementation shall use the following units without implicit conversion:

| Quantity | Symbol | Internal unit |
|---|---:|---:|
| Time | $t$, $\Delta t$, $T_1$, $T_2$ | ms |
| Magnetic field | $B_x$, $B_y$, $B_z$, $B_1$ | mT |
| Cyclic frequency | $f$, $\Delta f$ | kHz |
| Angular frequency | $\omega$, $\Omega$ | rad ms$^{-1}$ |
| Gyromagnetic ratio divided by $2\pi$ | $\bar\gamma=\gamma/(2\pi)$ | kHz mT$^{-1}$ |
| Gyromagnetic ratio | $\gamma=2\pi\bar\gamma$ | rad ms$^{-1}$ mT$^{-1}$ |
| Rotation angle and internal RF phase | $\theta$, $\phi$ | rad |

The identity

$$
1\ \mathrm{kHz}=1\ \mathrm{cycle\,ms^{-1}}
$$

makes $2\pi\bar\gamma B\,\Delta t$ dimensionless and expressed in radians when $\bar\gamma$ is in kHz/mT, $B$ is in mT, and $\Delta t$ is in ms.

RF phases may be read from or written to instrument files in degrees, but they must be converted explicitly to radians at the software boundary.

### 1.3 Gyromagnetic-ratio convention

Both $\bar\gamma$ and $\gamma$ are signed nuclear constants. Their sign must not be removed by an absolute value. The nuclear-constant table used by the software must cite its source and version.

The symbol $\bar\gamma$ always denotes cyclic frequency per field,

$$
\bar\gamma=\frac{\gamma}{2\pi},
$$

whereas $\gamma$ denotes angular frequency per field. Code, documentation, and manuscript equations must not use the same symbol for both quantities.

### 1.4 Complex RF convention

The complex RF waveform is defined as

$$
B_1(t)=B_x(t)+iB_y(t).
$$

For an RF magnitude $A(t)\geq0$ and phase $\phi(t)$,

$$
B_1(t)=A(t)e^{i\phi(t)},
$$

so that

$$
B_x(t)=A(t)\cos\phi(t),
\qquad
B_y(t)=A(t)\sin\phi(t).
$$

Consequently, phase $0$ represents a field along $+x$, and phase $+\pi/2$ represents a field along $+y$. A pulse axis is therefore determined by the complex RF phase; the physical propagation interface should not require a separate ambiguous `axis` argument.

### 1.5 Resonance-offset convention

The signed rotating-frame frequency offset is defined as

$$
\Delta f=f_{\mathrm{spin}}-f_{\mathrm{RF}}.
$$

Both frequencies must use the same signed-frequency and rotating-frame convention. This point is especially important for nuclei with negative $\gamma$; a positive frequency magnitude reported by an instrument is not automatically a signed Larmor frequency.

For the numerical model, $\Delta f$ is the authoritative rotating-frame parameter: a positive $\Delta f$ produces a positive $z$ component of the angular-frequency vector, independent of the sign of $\bar\gamma$.

### 1.6 Effective field and angular-frequency vector

The rotating-frame effective magnetic field is

$$
\mathbf B_{\mathrm{eff}}(t)
=
\begin{pmatrix}
B_x(t)\\[4pt]
B_y(t)\\[4pt]
\dfrac{\Delta f}{\bar\gamma}
\end{pmatrix}.
$$

This effective-field representation is valid for $\bar\gamma\neq0$. The corresponding angular-frequency vector is

$$
\boldsymbol\Omega_{\mathrm{eff}}(t)
=
2\pi\bar\gamma\,\mathbf B_{\mathrm{eff}}(t)
=
\begin{pmatrix}
2\pi\bar\gamma B_x(t)\\[4pt]
2\pi\bar\gamma B_y(t)\\[4pt]
2\pi\Delta f
\end{pmatrix}.
$$

The angular-frequency-vector form is preferred in the numerical kernel because it makes the offset convention explicit and avoids dividing by $\bar\gamma$.

### 1.7 Bloch equation

PULSIM adopts the cross-product convention

$$
\frac{d\mathbf M}{dt}
=
\boldsymbol\Omega_{\mathrm{eff}}\times\mathbf M
-
\begin{pmatrix}
M_x/T_2\\[4pt]
M_y/T_2\\[4pt]
(M_z-M_0)/T_1
\end{pmatrix}.
$$

Equivalently,

$$
\frac{d\mathbf M}{dt}
=
\gamma\,\mathbf B_{\mathrm{eff}}\times\mathbf M
-
\begin{pmatrix}
M_x/T_2\\[4pt]
M_y/T_2\\[4pt]
(M_z-M_0)/T_1
\end{pmatrix}.
$$

The component equations are

$$
\frac{dM_x}{dt}
=
\Omega_y M_z-\Omega_z M_y-\frac{M_x}{T_2},
$$

$$
\frac{dM_y}{dt}
=
\Omega_z M_x-\Omega_x M_z-\frac{M_y}{T_2},
$$

$$
\frac{dM_z}{dt}
=
\Omega_x M_y-\Omega_y M_x-\frac{M_z-M_0}{T_1}.
$$

Here $M_0$ is the equilibrium longitudinal magnetization in the selected normalization. The usual normalized initial condition is

$$
\mathbf M(0)=
\begin{pmatrix}
0\\0\\M_0
\end{pmatrix},
\qquad M_0=1.
$$

### 1.8 Observable consequences of the convention

The following are defining tests, not optional examples:

1. For positive $\bar\gamma$, an on-resonance positive $x$-directed $90^\circ$ pulse maps

   $+M_z\longrightarrow-M_y.$

2. For positive $\bar\gamma$, an on-resonance positive $y$-directed $90^\circ$ pulse maps

   $+M_z\longrightarrow+M_x.$

3. Define the complex transverse magnetization as

   $M_+=M_x+iM_y.$

   During free precession with $\Delta f>0$ and without relaxation,

   $M_+(t)=M_+(0)e^{+i2\pi\Delta f t}.$

   This must be tested at a phase that distinguishes the two sign conventions.
   At $\Delta f\,t=0.5$ both give $-1$, and at integer values both give $+1$.
   Use $\Delta f\,t=0.25$, where the conventions give $+i$ and $-i$.

4. With zero RF, zero offset, and infinite relaxation times, the magnetization is unchanged.

5. With finite relaxation and no applied field,

   $M_x(t)=M_x(0)e^{-t/T_2},$

   $M_y(t)=M_y(0)e^{-t/T_2},$

   $M_z(t)=M_0+[M_z(0)-M_0]e^{-t/T_1}.$

Every backend must reproduce these results within a documented numerical tolerance.

### 1.9 Implementation contract derived from Section 1

The implementation shall obey the following rules:

- The reference backend uses floating-point 64-bit arithmetic.
- RF waveforms entering the propagator represent physical $B_1$ values in mT, not unspecified normalized amplitudes.
- RF phase is represented through the real and imaginary parts of $B_1$.
- The propagator receives $\Delta f$ explicitly in kHz.
- No internal function silently converts between Hz and kHz, seconds and milliseconds, or degrees and radians.
- Signed $\bar\gamma$ is retained.
- The zero-field case is handled analytically and must never generate a division-by-zero result.
- Coordinate-changing pulse operations are constructed by RF phase, not by changing the mathematical meaning of the field components.
- Display conventions used by an instrument or plotting package are kept separate from the physical convention used by the numerical kernel.

### 1.10 Convention decisions

Each choice below is recorded together with where the code follows it.

1. RESOLVED (2026-12-03). Retain $B_1=B_x+iB_y$. `Pulse.apply` (`pulse_oo.py`)
   and the `sim_*` functions (`simulate.py`) pass the real part of the RF
   envelope as $B_x$ and the imaginary part as $B_y$.
2. RESOLVED (2026-09-11). Retain $d\mathbf M/dt=\boldsymbol\Omega\times\mathbf M$,
   the sense already implemented by `bloch_rotate` and by the density-matrix
   path, and covered by the product-operator oracle in
   `tests/test_bloch_rotate_levitt_convention.py`. This draft previously wrote
   $\mathbf M\times\boldsymbol\Omega$, the opposite sense; Sections 1.7, 1.8
   and 1.11 have been corrected to match the implementation. No computed
   result changed.
3. RESOLVED (2026-12-03). Retain $\Delta f=f_{\mathrm{spin}}-f_{\mathrm{RF}}$,
   using signed frequencies. Offsets enter as `df` in kHz and become
   `Bz = df / Gamma` (`bloch_delay`, `Pulse.apply`), so a positive `df` gives a
   positive $z$ rotation rate for either sign of $\bar\gamma$ (Section 1.5).
4. RESOLVED (2026-12-03). Radians internally: `Pulse(flip=...)` and
   `IdealPulse(flip, phase)` take radians. Degrees appear only at the display
   boundary (`RFShape.phase_profile`) and in error messages.
5. RESOLVED (2026-12-03). The nutation frequency is positive for every
   nucleus, following Levitt's *Spin Dynamics* (reference 4): a pulse of a
   given phase turns the magnetization the same way whatever the sign of
   $\bar\gamma$. Section 4.5 states how the calibration achieves this and
   where it does not apply; `tests/test_negative_gamma.py` checks it.

### 1.11 Convention statement for comparison with other software

PULSIM's rotation sense is

$$
\frac{d\mathbf M}{dt}=\boldsymbol\Omega_{\mathrm{eff}}\times\mathbf M,
$$

equivalently, in product-operator form,

$$
I_z\;\xrightarrow{\;\theta I_x\;}\;I_z\cos\theta-I_y\sin\theta,
$$

so a $90^\circ$ pulse of phase $0$ takes $+I_z$ to $-I_y$, a $90^\circ$ pulse of
phase $\pi/2$ takes $+I_z$ to $+I_x$, and during free precession
$M_+(t)=M_+(0)e^{+i2\pi\Delta f t}$. This is the Ernst/Levitt convention
$R_\alpha(\beta)=\exp(-i\beta I_\alpha)$ used by the density-matrix path.

**What is and is not convention-dependent.** $|M_+|$, $M_z$, excitation and
inversion profiles, bandwidths, and every pulse-calibration quantity are
independent of this choice. Only the sign of the transverse components and the
sense of the phase profile depend on it.

**Comparing with another simulator or a spectrometer.** If the other tool's
$90^\circ$ phase-$0$ pulse takes $+I_z$ to $+I_y$, or it reports $M_+$ with the
opposite imaginary sign, it uses the conjugate convention. Compare magnitudes
first; to compare phase, take the complex conjugate of the transverse
magnetization, equivalently negate $M_y$. Display conventions in instrument
software may differ from that software's own internal convention, so verify
against a known case rather than assuming.

**A test that distinguishes them.** Free precession with $\Delta f\,t=0.25$
gives $M_+=+i$ under PULSIM's convention and $-i$ under the conjugate. Values
such as $\Delta f\,t=0.5$, or any integer, are degenerate and cannot tell the
two apart.

---

## References for Section 1

1. F. Bloch, “Nuclear Induction,” *Physical Review* **70**, 460–474 (1946). DOI: [10.1103/PhysRev.70.460](https://doi.org/10.1103/PhysRev.70.460).
2. R. K. Harris et al., “NMR nomenclature. Nuclear spin properties and conventions for chemical shifts,” *Pure and Applied Chemistry* **73**, 1795–1818 (2001). DOI: [10.1351/pac200173111795](https://doi.org/10.1351/pac200173111795).
3. NIST, “2022 CODATA Recommended Values of the Fundamental Physical Constants,” [complete constants listing](https://physics.nist.gov/cuu/pdf/all.pdf).
4. M. H. Levitt, *Spin Dynamics: Basics of Nuclear Magnetic Resonance*, 2nd ed. (Wiley, Chichester, 2008), Sections 10.6–10.8.

---

## 2. Exact constant-field propagation without relaxation

**Status:** Draft completed 2026-12-04. Describes `bloch_rotate` and
`bloch_rotate_batch` in `PULSIM/bloch.py`, the rotation matrices `cpu_rot` and
`cpu_rot_batch` in `PULSIM/mat_operator.py`, and the backends of
`PULSIM/backend.py`.

### 2.1 Scope

Without relaxation the Bloch equation of Section 1.7 reduces to
$d\mathbf M/dt=\boldsymbol\Omega_{\mathrm{eff}}\times\mathbf M$, which is
linear and homogeneous. When the field is constant over a step, its solution
is an exact rotation. This section states that rotation and how PULSIM
computes it, formalizing the rotation contract of Sections 1.6–1.9.
Relaxation is added in Section 3; how finely a continuous waveform must be
sampled into constant steps is roadmap item 5.

### 2.2 The exact solution over one step

For a field $\mathbf B$ constant over a step $\Delta t$,

$$
\mathbf M(t+\Delta t)=\mathsf R(\hat{\mathbf n},\beta)\,\mathbf M(t),\qquad
\beta=2\pi\bar\gamma\,|\mathbf B|\,\Delta t,
$$

where $\hat{\mathbf n}$ is the direction of the field, turned by the pulse
phase $\phi_p$ of Section 4.2, and $\mathsf R(\hat{\mathbf n},\beta)$ is the
right-handed rotation by $\beta$ about $\hat{\mathbf n}$:

$$
\mathsf R(\hat{\mathbf n},\beta)\,\mathbf M=\mathbf M\cos\beta+(\hat{\mathbf n}\times\mathbf M)\sin\beta+\hat{\mathbf n}\,(\hat{\mathbf n}\cdot\mathbf M)(1-\cos\beta).
$$

This is the exponential of the cross-product operator of Section 1.7: a
rotation by $|\boldsymbol\Omega|\,\Delta t$ about
$\boldsymbol\Omega=2\pi\bar\gamma\mathbf B$. For negative $\bar\gamma$,
$\beta$ is negative and $\boldsymbol\Omega$ points against $\mathbf B$; the
two descriptions are the same rotation. A field calibrated by `Pulse` is
already scaled so that the sense does not depend on the sign of $\bar\gamma$
(Section 4.5).

### 2.3 How the rotation is built

`bloch_rotate` aligns the field with $z$, rotates about $z$, and undoes the
alignment. With

$$
\hat{\mathbf n}=\begin{pmatrix}\sin\theta\cos\phi\\ \sin\theta\sin\phi\\ \cos\theta\end{pmatrix},\qquad
\phi=\operatorname{atan2}(B_y,B_x)+\phi_p,\qquad
\theta=\operatorname{atan2}\!\bigl(\sqrt{B_x^2+B_y^2},\,B_z\bigr),
$$

the rotation is

$$
\mathsf R(\hat{\mathbf n},\beta)=\mathsf R_z(\phi)\,\mathsf R_y(\theta)\,\mathsf R_z(\beta)\,\mathsf R_y(-\theta)\,\mathsf R_z(-\phi),
$$

with the active, right-handed matrices

$$
\mathsf R_z(\alpha)=\begin{pmatrix}\cos\alpha&-\sin\alpha&0\\ \sin\alpha&\cos\alpha&0\\ 0&0&1\end{pmatrix},\qquad
\mathsf R_y(\alpha)=\begin{pmatrix}\cos\alpha&0&\sin\alpha\\ 0&1&0\\ -\sin\alpha&0&\cos\alpha\end{pmatrix}.
$$

A zero field gives $\beta=0$ and, because $\operatorname{atan2}(0,0)=0$,
well-defined angles, so the step is the identity (Section 1.8, item 4).
`bloch_rotate_batch` builds the same rotation for many offsets at once, one
field per offset; the offsets differ only in $B_z=\Delta f/\bar\gamma$.

### 2.4 Sequences of constant steps

A shaped pulse is a sequence of samples, each held constant for $\Delta t$.
`Pulse.apply` gives sample $k$ the field
$\mathbf B_k=(\operatorname{Re}B_{1,k},\,\operatorname{Im}B_{1,k},\,\Delta f/\bar\gamma)$
and applies the steps in order,

$$
\mathbf M_N=\mathsf R_N\cdots\mathsf R_2\,\mathsf R_1\,\mathbf M_0,
$$

which is exact for a field that is piecewise constant on the sample grid.
How well that grid represents a continuous waveform is roadmap item 5. A delay
(`bloch_delay`) is a single step with $\mathbf B=(0,0,\Delta f/\bar\gamma)$
and is exact for any length.

### 2.5 Backends

`NumpyBackend` computes in 64-bit floating point and is the reference.
`TorchBackend` is experimental: it computes in 32-bit floating point, agrees
with the reference to about $10^{-6}$, and implements rotation only.
`bloch_relax_rotate_batch` with both relaxation times `None` returns the
result of `bloch_rotate_batch` bit for bit (Section 3.5).

### 2.6 Implementation contract

- Each constant step is one rotation by $\beta=2\pi\bar\gamma|\mathbf B|\Delta t$
  about the direction of the field, built as in Section 2.3; there is no
  numerical integration within a step.
- The pulse phase enters only as the added azimuth $\phi_p$.
- The rotation matrices are active and right-handed; the sense of rotation is
  fixed by Section 1.7 and is not chosen per backend.
- A zero field leaves the magnetization unchanged.
- Without relaxation, adding the relaxation machinery changes nothing, bit
  for bit.

### 2.7 Validation requirements

Section 2 is satisfied only if all of the following hold.

1. `bloch_rotate` reproduces Rodrigues' formula of Section 2.2 for random
   fields and vectors (`tests/test_bloch_rotate_correctness.py`).
2. $90^\circ_x$, $90^\circ_y$, $180^\circ_x$ and $45^\circ$-phase pulses, free
   precession at both offset signs, and a general effective field give the
   rotations of Sections 1.8 and 1.11 (`tests/test_bloch_rotate_levitt_convention.py`).
3. With zero relaxation rates, the exact affine propagator of Section 3.4
   reduces to `bloch_rotate` (`tests/test_relaxation.py`).
4. Axis labels and the agreement of the Bloch and density-matrix engines are
   checked as in Section 4.8 item 1 and Section 10.11 item 2.
5. `TorchBackend` reproduces Rodrigues' formula to its float32 tolerance
   (`tests/test_torch_bloch_rotate_correctness.py`; skipped when torch is not
   installed).

### 2.8 Known limitations

The rotation is exact for a piecewise-constant field only; a continuous
waveform carries the error of its sampling (roadmap item 5). `TorchBackend`
is float32 and has no relaxation.

---

## 3. Relaxation and exact affine propagation

**Status:** Draft completed 2026-09-11, implemented in `PULSIM/bloch.py`.

### 3.1 Scope

This section specifies phenomenological $T_1$ and $T_2$ relaxation of a single
bulk magnetization vector, and the propagation of the resulting inhomogeneous
linear equation. It covers relaxation during free evolution and during an
applied RF field.

Not in scope, and not claimed by any function specified here: diffusion,
chemical exchange, cross-relaxation and the nuclear Overhauser effect,
radiation damping, scalar-coupled multi-spin relaxation, and any distinction
between $T_2$ and $T_2^{*}$. Relaxation is phenomenological throughout: the
rates are inputs, never derived from a motional model.

### 3.2 Relaxation matrix and equilibrium

$$
\mathbf R=\mathrm{diag}\!\left(\frac{1}{T_2},\ \frac{1}{T_2},\ \frac{1}{T_1}\right),
\qquad
\mathbf M_{\mathrm{eq}}=\begin{pmatrix}0\\0\\M_0\end{pmatrix}.
$$

$T_1$ and $T_2$ are in milliseconds, so the entries of $\mathbf R$ are in
$\mathrm{ms}^{-1}$, consistent with Section 1.2.

A relaxation time of `None` (equivalently $\infty$) means that component does
not relax and contributes a rate of exactly zero. A non-positive relaxation
time is an error, not shorthand for instantaneous relaxation, and must raise.

With this notation the Bloch equation of Section 1.7 is

$$
\frac{d\mathbf M}{dt}
=\boldsymbol\Omega_{\mathrm{eff}}\times\mathbf M-\mathbf R\left(\mathbf M-\mathbf M_{\mathrm{eq}}\right).
$$

### 3.3 Free relaxation

With $\boldsymbol\Omega_{\mathrm{eff}}=\mathbf 0$ the three components decouple
and the solution is closed-form:

$$
M_x(t)=M_x(0)\,e^{-t/T_2},\qquad
M_y(t)=M_y(0)\,e^{-t/T_2},
$$

$$
M_z(t)=M_0+\left[M_z(0)-M_0\right]e^{-t/T_1}.
$$

Implementations must use this expression during delays rather than any
stepped approximation. Two consequences are required to hold exactly rather
than approximately: with both relaxation times infinite the result is the
identity, and starting from $\mathbf M_{\mathrm{eq}}$ the result is
$\mathbf M_{\mathrm{eq}}$.

### 3.4 Exact affine propagation over a constant field

Over an interval on which $\boldsymbol\Omega_{\mathrm{eff}}$ is constant, the
equation of Section 3.2 is linear and inhomogeneous,

$$
\frac{d\mathbf M}{dt}=\mathbf L\,\mathbf M+\mathbf c,
\qquad
\mathbf L=\hat{\boldsymbol\Omega}-\mathbf R,
\qquad
\mathbf c=\mathbf R\,\mathbf M_{\mathrm{eq}},
$$

where $\hat{\boldsymbol\Omega}$ is the matrix representing the cross product,
$\hat{\boldsymbol\Omega}\mathbf M=\boldsymbol\Omega_{\mathrm{eff}}\times\mathbf M$:

$$
\hat{\boldsymbol\Omega}=
\begin{pmatrix}
0 & -\Omega_z & \Omega_y\\
\Omega_z & 0 & -\Omega_x\\
-\Omega_y & \Omega_x & 0
\end{pmatrix}.
$$

The exact solution over a step $\Delta t$ is therefore affine,
$\mathbf M\mapsto \mathbf A\mathbf M+\mathbf b$. Both $\mathbf A$ and
$\mathbf b$ are obtained from a single matrix exponential of the augmented
$4\times4$ generator

$$
\mathbf G=\begin{pmatrix}\mathbf L & \mathbf c\\ \mathbf 0 & 0\end{pmatrix},
\qquad
\exp(\mathbf G\,\Delta t)=
\begin{pmatrix}\mathbf A & \mathbf b\\ \mathbf 0 & 1\end{pmatrix}.
$$

The augmented form is required rather than the algebraically equivalent

$$
\mathbf M(\Delta t)=e^{\mathbf L\Delta t}\left(\mathbf M(0)+\mathbf L^{-1}\mathbf c\right)-\mathbf L^{-1}\mathbf c,
$$

because $\mathbf L$ is singular in precisely the case that matters most:
$T_1=T_2=\infty$, where $\mathbf L=\hat{\boldsymbol\Omega}$ and
$\hat{\boldsymbol\Omega}\,\boldsymbol\Omega_{\mathrm{eff}}=\mathbf 0$. The
augmented propagator never inverts anything and is well conditioned in that
limit.

This propagator is the **reference implementation**. It is exact but costs a
$4\times4$ matrix exponential per step, and is not the production path.

### 3.5 Operator splitting: the production path

Rotation and relaxation do not commute in general. Writing
$\mathbf R=r_2\mathbf I+(r_1-r_2)\,\mathbf e_z\mathbf e_z^{\mathsf T}$,

$$
\left[\hat{\boldsymbol\Omega},\mathbf R\right]=\mathbf 0
\quad\Longleftrightarrow\quad
T_1=T_2
\quad\text{or}\quad
\Omega_x=\Omega_y=0 .
$$

So the two generators commute exactly during a delay, where the effective
field is purely longitudinal, and in the isotropic-relaxation case; during a
transverse RF field with $T_1\neq T_2$ they do not.

The production path is therefore the symmetric (Strang) splitting

$$
\mathcal S(\Delta t)
=\mathcal E\!\left(\tfrac{\Delta t}{2}\right)\circ
\mathcal R(\Delta t)\circ
\mathcal E\!\left(\tfrac{\Delta t}{2}\right),
$$

where $\mathcal R$ is the pure rotation of Section 1 and $\mathcal E$ is the
closed-form relaxation of Section 3.3. Its local error is
$\mathcal O(\Delta t^{3})$ and its global error $\mathcal O(\Delta t^{2})$.
Relaxation is placed in the half-steps because it is the cheaper operation:
it is a closed form with no matrix.

Required behavior at the boundary: when both relaxation times are `None`, the
splitting must return the pure-rotation result **bit for bit**, guaranteed
structurally by an early return rather than by relying on a relaxation factor
evaluating to exactly $1.0$.

### 3.6 Implementation contract

| Requirement | Function |
|---|---|
| $\mathbf R$ from $T_1,T_2$; reject non-positive times | `relaxation_matrix` |
| Closed-form free relaxation, single vector or batch | `bloch_relax` |
| Exact affine step, reference implementation | `affine_propagate` |
| Strang-split step, production path | `bloch_relax_rotate_batch` |
| Relaxation-aware backend | `NumpyBackend(Gamma, T1, T2, M0)` |

`TorchBackend` implements rotation only. Passing $T_1$ or $T_2$ to it must
raise `NotImplementedError`: silently discarding them would return a wrong
answer rather than a slow one.

### 3.7 Validation requirements

Section 3 is satisfied only if all of the following hold. They are implemented
in `tests/test_relaxation.py`; none is a golden test.

1. $T_2$ decay and $T_1$ recovery reproduce Section 3.3 at several times,
   including the inversion-recovery null at $t=T_1\ln 2$.
2. $T_2$ leaves $M_z$ unchanged and $T_1$ leaves $M_x,M_y$ unchanged.
3. With relaxation off, `bloch_relax` is the exact identity and the split
   step is bit-identical to the pure rotation; with either time given alone,
   it is not.
4. `affine_propagate` reduces to `bloch_rotate` when $\mathbf R=\mathbf 0$
   and to `bloch_relax` when $\boldsymbol\Omega_{\mathrm{eff}}=\mathbf 0$,
   the latter across $\Delta t/T_2$ from $10^{-3}$ to $5$.
5. The Strang step converges to `affine_propagate` at second order, measured
   over three successive halvings of $\Delta t$ with $T_1\neq T_2$ and a
   tilted effective field.
6. Free precession at $\Delta f\,t=0.25$ carries $+x$ to $+y$, and to $-y$
   for the opposite offset sign, per Section 1.8 item 3. Values such as
   $\Delta f\,t=0.5$ must not be used: both phase conventions agree there.
7. Equilibrium is a fixed point; with RF off the long-time limit is
   $\mathbf M_{\mathrm{eq}}$; with RF left on it is the continuous-wave
   saturation steady state
   $M_z=M_0/(1+\omega_1^2T_1T_2)$, $M_y=-\omega_1T_2M_z$, $M_x=0$.
8. Non-positive relaxation times raise `ValueError` from both entry points.

### 3.8 Known limitations

Relaxation during a shaped pulse is second-order accurate, not exact, unless
$T_1=T_2$ or the field is purely longitudinal (Section 3.5). Users requiring
an exact answer for a single constant-field step should call the reference
propagator directly. Both $T_1$ and $T_2$ are scalar and isotropic; no
orientation or site dependence is modeled.

---
## 4. RF phase, pulse calibration, offsets, and negative-gyromagnetic-ratio nuclei

**Status:** Draft started 2026-12-04. Describes `PULSIM/pulse_oo.py`,
`AreaCalibration` in `PULSIM/calibration.py`, the envelope and phase handling
of `PULSIM/rf_shape.py`, and the pulse phase in `PULSIM/bloch.py` and
`PULSIM/liouville.py`.

### 4.1 Scope

A shape is a dimensionless complex envelope (Section 1.4). This section states
how PULSIM turns it into the RF field that the propagators of Sections 1–3 and
10 receive: the phase that orients the pulse in the rotating frame, the
amplitude that sets its rotation angle, the offsets at which it acts, and the
sign conventions for nuclei with negative gyromagnetic ratio.

`Pulse` is the single calibration entry point. The Bloch engine
(`Pulse.apply`) and the density-matrix engine (`ShapePulseSegment`,
`SimultaneousPulses`) both take their field from `Pulse.calibrated_rf()`, so a
pulse is calibrated the same way in both. `IdealPulse` and
`RawShapedPulseSegment` bypass calibration by design (Section 10.5).

The section covers pulses calibrated from their area, the default for every
shape that does not declare itself adiabatic. Adiabatic pulses take their
amplitude from $Q$ and the sweep rate instead (Section 6); Sections 4.2, 4.3,
4.5 and 4.6 apply to them unchanged. How finely a waveform must be sampled is
roadmap item 5, and how vendor files are parsed and their intent read is
Section 9.

### 4.2 Pulse phase

A pulse is oriented in the rotating frame by its phase $\phi_p$, set with
`Pulse(..., axis=...)` (and `IdealPulse(flip, phase)`, Section 10.5). The
phase is given either as a label or directly in radians:

| `axis` | $\phi_p$ | Rotation axis of a real waveform |
|---|---:|---|
| `"x"` | $0$ | $+x$ |
| `"y"` | $\pi/2$ | $+y$ |
| `"-x"` | $\pi$ | $-x$ |
| `"-y"` | $-\pi/2$ | $-y$ |
| a number | that value, in rad | — |

A number is how phase cycling is written: any phase is accepted, not only
the four cardinal ones. Any other label, `"z"` included, is refused.

The phase multiplies the whole calibrated waveform,

$$
B_{1,k}\;\longrightarrow\;e^{i\phi_p}\,B_{1,k},
$$

so it turns the transverse field of every sample by $\phi_p$ about $z$:

$$
\begin{pmatrix}B_x'\\ B_y'\end{pmatrix}=\begin{pmatrix}\cos\phi_p&-\sin\phi_p\\ \sin\phi_p&\cos\phi_p\end{pmatrix}\begin{pmatrix}B_x\\ B_y\end{pmatrix}.
$$

The pulse phase is separate from any phase the waveform itself carries
(Section 4.3), and it adds to it. The two engines apply it at different
places with the same result: the density-matrix engine multiplies
`Pulse.calibrated_rf()` by $e^{i\phi_p}$ before building the Hamiltonian
(Section 10.5), and the Bloch engine adds $\phi_p$ to the azimuth of the
field inside `bloch_rotate_batch`. Both read the same table, `_AXIS_OFFSET` in
`bloch.py` and `_AXIS_PHASE` in `liouville.py`, so one `Pulse` gives the
same rotation in both.

### 4.3 Waveform phase, displayed phase, and vendor files

**The waveform's own phase.** Besides the pulse phase of Section 4.2, every
sample of the envelope carries its own phase, $\arg B_{1,k}$ in the convention
of Section 1.4. A real envelope has phase $0$ where it is positive and $\pi$
where it is negative, so a negative lobe rotates about the opposite axis
(Section 4.4). Phase-modulated shapes, the adiabatic sweeps among them, are
complex, and the analytic ones in `rf_shape.py` are written directly in this
convention, as an amplitude times $e^{+i\phi(t)}$.

**Vendor files store the opposite sign.** A Bruker shape file lists an
amplitude $A_k$ and a phase $\varphi_k$ in degrees for every sample.
`FileShape` builds the envelope as

$$
B_{1,k}\propto A_k\,e^{-i\varphi_k},\qquad\text{so}\qquad \arg B_{1,k}=-\varphi_k,
$$

that is, a phase read from a file is the negative of the physical phase of
Section 1.4. The sign was fixed by comparison with TopSpin 4.2.0 (NMR-Sim):
NMR-Sim reports $M_y$ with the opposite sign to PULSIM, the conjugate
convention of Section 1.11, and with that one sign accounted for the
excitation profiles of the vendor shapes agree in $M_x$, $M_y$ and $M_z$
(`benchmarks/compare_topspin.py`). `VarianShape` inherits the same
construction from `FileShape`.

**The displayed phase follows the files.** `RFShape.phase_profile`, which
the notebooks plot as the RF phase, reports

$$
\varphi^{\mathrm{display}}_k=\bigl(-\arg B_{1,k}\bigr)\bmod 360^\circ,
$$

in degrees, so a vendor file is displayed with the phases written in it, and
an analytic shape with the sign a spectrometer would show. This is a display
convention only, kept apart from the physical one as Section 1.9 requires:
nothing that propagates reads `phase_profile`. When a phase is read off a
PULSIM figure and compared with Section 1.4, its sign must be reversed.

### 4.4 Amplitude calibration of amplitude-modulated pulses

A shape that does not declare itself adiabatic is calibrated from its area
(`AreaCalibration`): the flip angle $\theta$ is a literal rotation angle, and
the peak RF amplitude is whatever makes the on-resonance rotation equal to
it. For an envelope of $N$ samples $a_k$ over a duration $T$,

$$
\theta=2\pi\,\nu_{1,\max}\,T\,s,\qquad
s=\frac{1}{N}\sum_{k=1}^{N}\frac{\operatorname{Re}a_k}{\max_j|a_j|},
$$

where $s$ is the normalized signed integral of the envelope, the quantity a
Bruker file stores as `SHAPE_INTEGFAC`. `Pulse` inverts this and scales the
envelope to a field in mT:

$$
\nu_{1,\max}=\frac{\theta}{2\pi\,T\,s},\qquad
B_{1,\max}=\frac{\nu_{1,\max}}{\bar\gamma},\qquad
B_{1,k}=B_{1,\max}\,\frac{a_k}{\max_j|a_j|}.
$$

With $\theta$ in rad, $T$ in ms and $\nu_{1,\max}$ in kHz the product is
dimensionless (Section 1.2). The overall scale of the envelope cancels, so a
shape's `amplitude` parameter has no effect on a calibrated pulse.

**Signed, not absolute.** A negative lobe rotates about $-x$ and undoes part of
the rotation of the positive lobes; its area is subtracted, not added. For
selective pulses the difference is large: for E-BURP-2, $s=0.061$, while the
same sum taken over $|a_k|$ gives $0.289$. Calibrating from the absolute area
would make the pulse almost five times too weak.

**What the flip angle means.** On resonance a real envelope rotates about a
fixed axis, rotations about one axis add, and the pulse turns the
magnetization by exactly $\theta$. Off resonance, or for an envelope whose
phase varies, $\theta$ is a calibration label rather than the rotation that
occurs; the actual rotation is what the propagator computes.

**Only the real part enters $s$.** For a real envelope, or one with 0/180°
steps, this is exact. For a phase-modulated envelope that is not declared
adiabatic, $s$ is the projection of the envelope onto $x$, and it can be close
to zero, which makes $\nu_{1,\max}$ unreasonably large; such a pulse should be
calibrated by giving its amplitude directly (Section 4.9).

**Giving the amplitude directly.** `Pulse(shape, nu1_max=...)` sets
$\nu_{1,\max}$ in kHz and skips the area calibration; the flip angle, if
given, is then not used to scale the RF. An area-calibrated shape without
either `flip` or `nu1_max` raises `ValueError`. Every other step — the
division by $\bar\gamma$ and the scaling of the envelope — is the same in both
cases.

### 4.5 Nuclei with negative gyromagnetic ratio

PULSIM follows the convention of Levitt's *Spin Dynamics* (reference 1): the
nutation frequency is positive for every nucleus, so a pulse of a given
phase turns the magnetization the same way whatever the sign of $\bar\gamma$.
A $90^\circ$ pulse of phase $x$ takes $I_z$ to $-I_y$ for $^{1}$H and for
$^{15}$N alike (Section 1.8). The sign of $\bar\gamma$ is absorbed into the
reference phase of the rotating frame, $\pi$ for $\bar\gamma>0$ and $0$ for
$\bar\gamma<0$, rather than into the sense of rotation.

**How the calibration produces it.** The area calibration of Section 4.4
gives a positive $\nu_{1,\max}$ for a positive flip angle, and the field is
$B_{1,\max}=\nu_{1,\max}/\bar\gamma$. For a nucleus with negative
$\bar\gamma$ the field in mT therefore comes out negative, and the rotation
rate that the propagators see,

$$
2\pi\bar\gamma\,B_{1,k}=2\pi\,\nu_{1,\max}\,\frac{a_k}{\max_j|a_j|},
$$

does not depend on the sign of $\bar\gamma$. The adiabatic calibration of
Section 6 ends in the same division and behaves the same way. The negative
field is the field in the rotating frame of this convention, not a statement
about the direction of the laboratory-frame field. `IdealPulse` and
`RawShapedPulseSegment` carry no $\bar\gamma$ and follow the convention
directly (Section 10.5).

**Offsets are not affected.** The offset $\Delta f$ enters the angular
frequency as $2\pi\Delta f$, independent of the sign of $\bar\gamma$
(Section 1.5), and offsets computed from chemical shifts are signed the same
way for every nucleus (Section 4.6).

**Where the convention does not reach.** It is a property of the calibration,
not of the propagator. A field passed in mT directly to `bloch_rotate`,
`bloch_rotate_batch` or `Backend.rotate`, bypassing `Pulse`, turns with the
sign of $\bar\gamma$: a positive $B_x$ takes $I_z$ to $-I_y$ for $^{1}$H but
to $+I_y$ for $^{15}$N. A negative `nu1_max` reverses the rotation for every
nucleus.

**Comparing with a spectrometer.** Which sense a real instrument realizes
also depends on how its receiver and transmitter mix frequencies
(reference 2), so agreement in sign with a particular spectrometer is not
guaranteed by this convention. Compare magnitudes first, and fix the sign
against a known case, as Section 1.11 describes.

### 4.6 Offsets from chemical shifts

Offsets are usually known as chemical shifts. `ppm_to_khz(ppm, ref_ppm, mhz)`
and `nucleus_mhz(b0_mhz, nucleus)` (`PULSIM/bloch_siegert.py`) convert a shift
$\delta$ from a reference $\delta_{\mathrm{ref}}$, both in ppm, into an
offset in kHz:

$$
\Delta f=(\delta-\delta_{\mathrm{ref}})\,\frac{\nu_0}{1000},\qquad
\nu_0=\nu_{\mathrm{H}}\left|\frac{\bar\gamma}{\bar\gamma_{\mathrm{H}}}\right|,
$$

where $\nu_0$ is the frequency of the nucleus in MHz and $\nu_{\mathrm{H}}$
the $^{1}$H frequency of the magnet. For $^{13}$C at 600 MHz,
$\nu_0=150.9$ MHz, and 176 ppm lies $+18.11$ kHz from 56 ppm.

Because $\nu_0$ is taken as a magnitude, the offset increases with the
chemical shift for every nucleus, whatever the sign of $\bar\gamma$. This is
the sense in which spectrometers report offsets. As Section 1.5 warns, such a
value is not by itself a signed Larmor frequency; PULSIM takes it as the
signed rotating-frame offset $\Delta f$ of Section 1.5 and uses that one
convention everywhere, so relative positions are consistent: a spin at a
higher shift precesses in the positive sense relative to the carrier, for
$^{1}$H and $^{15}$N alike. Whether a particular instrument shows the same
absolute sense depends on its frame conventions (Section 4.5).

**Pulses played away from the carrier** follow the same convention. A
frequency-shifted pulse (`OffsetPulse`, Section 11) carries the phase ramp

$$
B_{1,k}\;\longrightarrow\;B_{1,k}\,e^{\,i2\pi\nu_p(t_k-t_a)},
$$

with $\nu_p$ its offset in kHz and $t_a$ the point of the pulse where the ramp
is zero (`align`). A pulse shifted by $\nu_p$ acts on the spins at
$\Delta f=\nu_p$, for positive and negative $\bar\gamma$ alike, because the
calibration of Section 4.5 leaves the sense of rotation independent of the
sign of $\bar\gamma$.

### 4.7 Implementation contract

The calibration and phase handling shall obey the following rules:

- `Pulse` is the only place where a normalized envelope becomes a field. Both
  engines take that field from `Pulse.calibrated_rf()`; `IdealPulse` and
  `RawShapedPulseSegment` are the only, documented exceptions.
- The pulse phase is applied once to the whole waveform, as $e^{i\phi_p}$ in
  the density-matrix engine and as the equivalent shift of the field's
  azimuth in the Bloch engine. Both read the same four-label table; any other
  label is refused.
- A phase read from a vendor file is converted to the physical phase at
  import, as $A_k e^{-i\varphi_k}$. `RFShape.phase_profile` is for display
  only and is never read by a propagator.
- Resampling a vendor file interpolates the complex field, never the phase
  column.
- The area calibration uses the normalized signed integral of the real part
  of the envelope, never its absolute value, and no empirical factor.
- An explicit `nu1_max` in kHz takes precedence over the flip angle; an
  area-calibrated pulse given neither raises.
- The field is $B_{1,\max}=\nu_{1,\max}/\bar\gamma$ with the signed
  $\bar\gamma$ of the pulse's backend, and the same $\bar\gamma$ is used to
  rotate: `Pulse.Gamma` reads `backend.Gamma` rather than storing its own.
- Offsets enter in kHz with a sign independent of $\bar\gamma$; conversion
  from ppm uses the magnitude of the ratio of gyromagnetic ratios.

### 4.8 Validation requirements

Section 4 is satisfied only if all of the following hold.

1. Every axis label equals its numeric phase, a pulse about $-x$ undoes the
   same pulse about $+x$, an unknown label is refused, and `Pulse.apply` and
   the density-matrix engine agree for all four labels
   (`tests/test_bloch_axis_labels.py`).
2. The area calibration is the signed-integral formula of Section 4.4 to
   $10^{-12}$, with no empirical factor of two, and an explicit `nu1_max`
   takes precedence (`tests/test_calibration.py`).
3. A normalized sinc keeps its envelope when its duration changes, its
   $\nu_{1,\max}$ scales as $1/T$, and its bandwidth–duration product is
   constant (`tests/test_sinc_normalization.py`).
4. $^{1}$H, $^{13}$C and $^{15}$N turn the same way in both engines, and a
   calibrated pulse on $^{15}$N carries a negative $B_1$
   (`tests/test_negative_gamma.py`).
5. A pulse built from a file obeys Section 1.8 (`tests/test_jhl_fixture_import.py`),
   and 0/180° rows of a Varian file become negative lobes
   (`tests/test_varian_import.py`).
6. Resampling a file interpolates the complex field: a wrapped phase ramp
   stays a ramp, and resampled HypSec, E-BURP-2 and RE-BURP match the shapes
   built at the finer grid (`tests/test_fileshape_resample_phase.py`).
7. `ppm_to_khz` and `nucleus_mhz` give the expected offsets, and a
   frequency-shifted pulse acts at its own offset for $^{1}$H and $^{15}$N
   (`tests/test_bloch_siegert.py`).

Outside the test suite, `benchmarks/compare_topspin.py` compares excitation
profiles with TopSpin 4.2.0 (NMR-Sim) for both engines: with the sign of
$M_y$ reversed (Section 4.3) they agree within $5\times10^{-4}$ for six
pulses and within $0.016$ for all. It needs the vendor files of `wave/` and
is not run in CI.

### 4.9 Known limitations

- The area calibration uses only the real part of the envelope. A
  phase-modulated waveform that is not declared adiabatic can have $s$ close
  to zero and an unreasonably large $\nu_{1,\max}$; nothing guards against
  it yet. Such a pulse should be given `nu1_max` directly.
- `nu1_max` is not checked: a negative value reverses the rotation for every
  nucleus, and zero gives no pulse.
- The phase sign of Varian files is inherited from the Bruker convention and
  has been checked only on files with 0/180° phases; for continuously
  phase-modulated Varian files it is unverified.
- The figures show the phase in the file convention (Section 4.3), the
  opposite sign to Section 1.4.
- Fields passed directly to the low-level rotation functions bypass the
  convention of Section 4.5.
- The conventions of Sections 4.5 and 4.6 make PULSIM consistent with itself
  and with Levitt's textbook; agreement in absolute sign with a given
  spectrometer is not guaranteed and must be checked against a known case
  (Section 1.11).

## References for Section 4

1. M. H. Levitt, *Spin Dynamics: Basics of Nuclear Magnetic Resonance*, 2nd ed. (Wiley, Chichester, 2008), Sections 10.6–10.8.
2. M. H. Levitt and O. G. Johannessen, “Signs of frequencies and phases in NMR: the role of radiofrequency mixing,” *Journal of Magnetic Resonance* **142**, 190–194 (2000); an addendum to M. H. Levitt, *Journal of Magnetic Resonance* **126**, 164–182 (1997).

---

## 5. Sampled waveforms, numerical convergence, and validation

**Status:** Draft completed 2026-12-04. Describes how `PULSIM/rf_shape.py`
samples waveforms and how `PULSIM/pulse_oo.py`, `PULSIM/bloch.py` and
`PULSIM/liouville.py` play them.

### 5.1 Scope

Every step of both engines is exact for a field that is constant over the
step (Sections 2 and 10.7). The only numerical approximation in a pulse
without relaxation is therefore the representation of a continuous waveform
by $N$ constant samples. This section states how waveforms are sampled, how
the result converges with $N$, and how imported waveforms are resampled.
Relaxation adds the splitting error of Sections 3.5 and 10.9.

### 5.2 The sampling model

A shape of duration $T$ and $N$ points is played as $N$ samples, each held
for $\Delta t=T/N$ (`RFShape.dt`). The analytic shapes compute their samples
on a grid that includes both ends of the pulse,

$$
t_k=\frac{k\,T}{N-1},\qquad\text{held over}\qquad \Bigl[\frac{k\,T}{N},\,\frac{(k+1)\,T}{N}\Bigr),\qquad k=0,1,\dots,N-1,
$$

so a sample is evaluated up to one step away from the interval it is played
over. A waveform read from a file is played as the file gives it, one
sample per step, which is also how the spectrometer plays it.
`OffsetPulse` (Section 4.6) evaluates its phase ramp at the centre of each
step, $t_k=(k+\tfrac12)\,T/N$.

### 5.3 Convergence

The error of a profile is measured as

$$
\varepsilon(N)=\max_{\Delta f}\,\max_{i\in\{x,y,z\}}\bigl|M_i^{(N)}(\Delta f)-M_i^{(\infty)}(\Delta f)\bigr|\;\approx\;C\,N^{-p},
$$

with $M^{(\infty)}$ approximated by a centre-sampled waveform of 32 768
points. Because of the grid of Section 5.2, the analytic shapes converge at
first order, $p\approx1$. At the default $N=1000$:

| Shape | Pulse | $\varepsilon(1000)$ |
|---|---|---:|
| sinc | $90^\circ$, 1 ms | $1.1\times10^{-3}$ |
| E-BURP-2 | $90^\circ$, 1 ms | $4.9\times10^{-3}$ |
| Gaussian cascade Q5 | $90^\circ$, 1 ms | $5.6\times10^{-3}$ |
| HypSec | inversion, 2 ms | $1.5\times10^{-2}$ |
| WURST | inversion, 1 ms | $4.1\times10^{-2}$ |

The error halves each time $N$ doubles. Sampling at the centre of each step
would make smooth shapes converge at second order: $6.5\times10^{-5}$ for
the Gaussian cascade and $6.1\times10^{-4}$ for HypSec at $N=1000$ (Section
5.8). Shapes whose phase changes quickly, such as WURST, need more points for
the same accuracy whatever the grid: the phase step between samples should
stay well below $180^\circ$, and in practice below a few tens of degrees.

### 5.4 Resampling imported waveforms

`FileShape(resample_to=M)` interpolates a file onto $M$ evenly spaced points
over the pulse and plays them with $\Delta t=T/M$. The cubic spline runs
through the complex sample $A_k e^{-i\varphi_k}$, real and imaginary parts
separately (Section 4.3). Interpolating the amplitude and phase columns
instead, as PULSIM did before 1.1.0 was followed by the fix of 2026-12-04,
sweeps the phase through every value at a $360^\circ\to0^\circ$ wrap and turns
0/180° steps through $90^\circ$: resampling the Varian WURST file of the
test fixtures from 1000 to 2000 points changed its inversion profile by
$0.60$ that way and by $0.07$ with the complex interpolation. Resampling is
used by the `sim_*` functions of `simulate.py`; the notebooks play files as
they are.

### 5.5 Implementation contract

- Within a step the field is constant and the propagation is exact; all
  approximation lies in the sampling of the waveform.
- Every sample is held for $\Delta t=T/N$, with $N$ the number of samples
  actually played (after any resampling).
- A file is played sample for sample unless resampling is requested, and
  resampling interpolates the complex field.

### 5.6 Validation requirements

1. A resampled file takes $\Delta t$ from the resampled point count, and
   free precession during it is exact (`tests/test_fileshape_resample.py`;
   needs `wave/`).
2. Resampling interpolates the complex field
   (`tests/test_fileshape_resample_phase.py`).
3. A normalized sinc keeps its shape and calibration as its duration changes
   (`tests/test_sinc_normalization.py`).
4. The relaxation splittings converge at second order
   (`tests/test_relaxation.py`, `tests/test_liouville_relaxation.py`).

The convergence rates of Section 5.3 are measured, not yet asserted by a
test.

### 5.7 Known limitations

- Analytic shapes converge at first order in $N$ because of their sampling
  grid (Section 5.2); at the default 1000 points the profile error is
  $10^{-3}$–$10^{-2}$.
- Rapidly phase-modulated shapes need more points than smooth ones; there is
  no automatic check of the phase step between samples.

### 5.8 Open decision

Whether the analytic shapes should be sampled at the centre of each step.
It would make smooth shapes converge at second order, but it changes every
analytic waveform: the reference values of `tests/test_rf_shape_golden.py`
would have to be regenerated, and computed profiles, including published
figures, would move at the $10^{-3}$–$10^{-2}$ level.

---

## 6. Adiabatic pulses: calibration by Q

**Status:** Draft completed 2026-09-29, implemented in `PULSIM/calibration.py`,
`PULSIM/rf_shape.py` and `PULSIM/pulse_oo.py`. This section covers how an
adiabatic pulse's RF amplitude is determined. Sampling and convergence of
shaped pulses in general (roadmap item 5) are not yet drafted.

### 6.1 Scope and the rule

An amplitude-modulated pulse is calibrated from its signed area: the flip
angle fixes $\nu_{1,\max}$. **An adiabatic pulse is not.** Its behaviour is
set by how slowly the effective field turns compared with how large it is,
so its amplitude is fixed by an adiabaticity factor $Q$ and the frequency
sweep, and a flip angle plays no part in it. The two routes share one
propagator; only the calibration differs.

A shape is adiabatic when it *declares* `intent = "adiabatic"` (analytic
shapes) or when its file declares `SHAPE_EXMODE= Adiabatic` (Section 9.5).
It is never inferred from the waveform.

### 6.2 Definition of Q

With the instantaneous offset $\Delta\omega(t)$ taken from the phase of the
sampled envelope, and $t_c$ the time at which the sweep passes through
resonance, $\Delta\omega(t_c)=0$:

$$
Q=\frac{\omega_1(t_c)^2}{\left|\,d\Delta\omega/dt\,\right|_{t_c}},
\qquad
\omega_1(t_c)=2\pi\,\nu_{1,\max}\,A(t_c),
$$

where $A(t)\in[0,1]$ is the envelope amplitude relative to its peak. $Q$ is
evaluated **at resonance only**, as Bruker defines it; Section 6.9 states
what that does not guarantee. The design default is $Q=5$, Bruker's rule of
thumb for inversion.

In normalized time $u=t/T$ the sweep rate is $r/T^2$, where
$r=|d\Delta\omega/du|_{u_c}$ (rad per unit $u^2$) depends only on the
waveform. Hence

$$
\nu_{1,\max}=\frac{\sqrt{Q\,r}}{2\pi\,A(u_c)\,T}
\qquad[\mathrm{kHz},\ T\ \mathrm{in\ ms}].
$$

### 6.3 Hyperbolic secant: closed form

The design parameters follow Bruker's `SHL_` fields (Section 9.6):

$$
\beta=\operatorname{arccosh}(1/\text{trunc}),\qquad
\mu=\frac{\pi\,SW_{1\,\mathrm s}}{2\beta},
$$

with no $\tanh\beta$ factor. The waveform is truncated where
$\operatorname{sech}(\beta\tau)$ equals the truncation level, a point solved
exactly rather than searched for on a grid: with $\beta$ derived from the
truncation, that point falls exactly on a grid sample, and a grid search made
the pulse length depend on the last bit of `cosh` (x86 and ARM built pulses
0.06 % apart). The on-resonance sweep rate gives

$$
\nu_{1,\max}=\frac{a\,\beta}{\pi T}\sqrt{\mu Q},
\qquad
\frac{\nu_{1,\max}}{\sqrt Q}=\frac{a\,\beta\sqrt\mu}{\pi T},
$$

with $a=1$ for a full passage. At the Bruker defaults ($SW_{1\,\mathrm s}=20$
Hz, 1 % truncation) $\nu_{1,\max}/\sqrt Q = 4.107/T$ kHz, and $Q=5$ at
$T=2$ ms gives $4.5914$ kHz.

**Half passage.** `passage="half"` is the first half of the same full-passage
design (same $\beta$, $\mu$) stretched over the whole duration: the amplitude
rises from the truncation level to its peak and the sweep reaches resonance
exactly at the end, an adiabatic 90° excitation. A half passage of length $T$
is the first half of a full passage of length $2T$, so

$$
\nu_{1,\max}^{\text{half}}(T)=\nu_{1,\max}^{\text{full}}(2T),
\qquad\text{i.e. } a=\tfrac12 .
$$

No Bruker half-passage file was available, so how Bruker quotes `SHL_SW` for
a half passage is unconfirmed; here $SW_{1\,\mathrm s}$ always means the full
design's sweep, and the convention is labelled `pulsim_hs_half`, not
`bruker_…`.

### 6.4 Every other family: measured, not derived

The sweep rate at resonance differs by family (WURST, chirps, tanh/tan, the
constant-adiabaticity shapes), and HypSec's prefactor does not transfer.
Rather than a formula per family, $r$ and $A(u_c)$ are **measured from the
waveform** by `resonance_crossing()`:

1. The instantaneous offset is the phase step between neighbouring samples,
   taken wrap-safely as $\arg(s_{k+1}\,s_k^{*})$, and kept only where the
   amplitude exceeds $10^{-3}$ of its peak (the phase is undefined at a zero
   edge).
2. **Full passage:** the offset changes sign exactly once; $u_c$ is found by
   linear interpolation between the bracketing samples.
   **Half passage:** no sign change, and a local fit extrapolates to zero
   offset (within 1 % of the sweep) at one end, which becomes $u_c$.
   **Anything else** — no crossing, or several — has no single $Q$ and is
   refused.
3. $r$ is the linear coefficient of a cubic fitted over $\pm1\,\%$ of the
   samples centred on $u_c$, i.e. the slope *at* $u_c$. A straight-line fit
   averages over the bend of a tanh-like sweep and reads about 0.2 % low for
   HypSec.

Against the two closed forms available: HypSec full passage agrees to
$5\times10^{-6}$ (4001 points), $1.5\times10^{-5}$ (1001) and
$1.9\times10^{-4}$ (257); the HypSec half passage agrees with Section 6.3 to
$5\times10^{-6}$; WURST agrees with the linear-chirp rate $2\pi SW/T$ to
$2.5\times10^{-4}$. The error in $\nu_{1,\max}$ is half the error in $r$.

### 6.5 Family-specific rules

| shape | amplitude from | default |
|---|---|---|
| `hypsec` | closed form, Section 6.3 | $Q=5$, full passage |
| `sincos` | its own sweep (below) | implied $Q=8$ at defaults |
| `compositesmoothedchirp` | refused | supply `nu1_max` |
| every other analytic adiabatic shape | Section 6.4 | $Q=5$ |
| imported file (`FileShape`) | Section 6.4, **only if `q_mid` is given** | none |

**SinCos** (Bendall & Pegg, JMR 67, 376 (1986)): amplitude $\propto\sin$ and
offset $\propto\cos$ share one scale, so the effective field has constant
magnitude and turns uniformly. That fixes the amplitude from the sweep,
$\nu_{1,\max}=$ peak offset $=\text{factor}/T$, instead of leaving it free for
a chosen $Q$. The implied $Q$ (8 at factor 4, $T=2$ ms; 16 for the half
passage) is reported, not imposed. An explicit `q_mid` overrides the rule.

**Composite smoothed chirp** crosses resonance once per segment and has no
single $Q$. It refuses with `NotImplementedError`, whose message names
`nu1_max`; `Pulse.realized_q` then returns `None`.

**Imported files carry no $Q$** — Bruker does not store it (Section 9.8) — so
`FileShape` has no default: inheriting 5 would invent an amplitude the file
never specified.

### 6.6 The flip angle describes, it never scales

For an adiabatic shape `flip` records the intended operation. Each shape
declares a nominal rotation, `nominal_flip`: $\pi$ for the full-passage
families, $\pi/2$ for a HypSec or SinCos half passage, `SHAPE_TOTROT` for a
file, and `None` when unknown or for an area-calibrated shape. `Pulse` is
**silent** when $|\text{flip}|$ matches it and warns only on a mismatch or when
the nominal operation is unknown. It never changes the amplitude either way.
A warning emitted for every adiabatic pulse would teach users to ignore it.

### 6.7 Physical validation

The calibration is checked where it matters, in the Bloch engine
($T=2$ ms, on resonance, from $+z$):

| | result |
|---|---|
| every single-sweep analytic family at $Q=5$ | $M_z\le-0.999$ (limit $-0.99$) |
| the same families at $Q=2$ | $M_z\ge-0.948$ (limit $-0.97$) |
| HypSec half passage, $Q=5$ | $M_z=+0.010$, $\lvert M_{xy}\rvert=1.000$ |
| HypSec half passage, $Q=2$ | $M_z=+0.17$ |
| SinCos, default rule | $M_z=-0.9997$ |

The required $\nu_{1,\max}$ ranges from 1.1 to 14.2 kHz across the families,
yet $Q=5$ inverts and $Q=2$ does not for every one of them: Bruker's rule of
thumb, reproduced from first principles for each family rather than assumed.

Across the 47 adiabatic files of the corpus, 40 have a single resonance
crossing and calibrate once `q_mid` is given. The 7 refused cross resonance
more than once: the composite chirps `Crp60comp.4`, `Crp80comp.4` and
`Crp100comp.4`, `Crp_psyche.20`, and the tanh/tan files `TanhTan_half.test`,
`Tanhtan,300,50.250` and `Tanhtan,300,50,P5.1250`. The vendor `HypSec` file at $Q=5$, $T=2$ ms gives
$4.5914$ kHz from its own samples — the same value as Section 6.3.

### 6.8 Implementation contract

| Requirement | Function |
|---|---|
| Resonance crossing, sweep rate, amplitude | `calibration.resonance_crossing` → `ResonanceCrossing` |
| $Q$ calibration from a measured crossing | `calibration.NumericAdiabaticCalibration` |
| HypSec closed form, full and half | `calibration.AdiabaticCalibration` (`half_width` $=a$) |
| Choice of calibration per shape | `RFShape.calibration`, overridden by `HyperbolicSecant`, `SinCos`, `FileShape` |
| Design $Q$ | `RFShape.q_mid` (default 5); `FileShape.q_mid` (no default) |
| Nominal operation | `RFShape.nominal_flip` and overrides |
| Flip-angle check | `Pulse._warn_if_flip_is_meaningless` |
| Achieved $Q$ at a given amplitude | `Pulse.realized_q` |

### 6.9 Validation requirements

1. Swept shapes sweep the width they declare, cross resonance once at the
   centre, and do so independently of the sample count
   (`tests/test_adiabatic_sweep.py`) — the guard against the Hz × ms error
   that once made nine shapes sweep 1000× too fast.
2. `resonance_crossing` reproduces the HypSec and linear-chirp closed forms,
   finds a half passage at its edge, and refuses a composite and an unswept
   pulse (`tests/test_resonance_crossing.py`).
3. `NumericAdiabaticCalibration` reproduces `AdiabaticCalibration` for
   HypSec at $Q=2,5,10$; $\nu_{1,\max}/\sqrt Q$ is $Q$-independent and
   `q_for` inverts `nu1_for` (`tests/test_numeric_adiabatic_calibration.py`,
   `tests/test_calibration.py`).
4. $Q=5$ inverts and $Q=2$ does not, for every analytic family; SinCos obeys
   its own rule; the composite chirp refuses
   (`tests/test_adiabatic_calibration_all.py`).
5. The HypSec half passage matches $\nu^{\text{full}}(2T)$ exactly, matches
   the numerical calibration, and excites 90° in the Bloch engine
   (`tests/test_hypsec_half_passage.py`).
6. An imported adiabatic waveform calibrates from a given `q_mid`, refuses
   without one, and still accepts `nu1_max` with `realized_q is None`
   (`tests/test_fileshape_adiabatic_q.py`, no vendor file needed).
7. TanhTan's first half is the published half passage to $10^{-12}$
   (`tests/test_tanhtan_definition.py`).
8. A matching flip angle is silent, a mismatched one warns and names the
   nominal operation, and neither changes the amplitude
   (`tests/test_adiabatic_flip_warning.py`).

### 6.10 Known limitations

**$Q$ at resonance says nothing about bandwidth.** For TanhTan (de Graaf &
Nicolay, Concepts Magn. Reson. 9, 247 (1997), Eqs. 14–15; the full passage is
their half passage followed by its time reverse) the tan sweep is slowest at
resonance, and an isochromat at offset $D$ crosses resonance about
$1+(D\tan\kappa/(SW/2))^2$ times faster. At the published $\tan\kappa=20$,
$Q=5$ inverts ($M_z<-0.9$) only 2.2 kHz of a 40 kHz sweep; $\tan\kappa=5$
gives 10 kHz. This is the design of tanh/tan — a $B_1$-insensitive building
block for BIR-4 — not a defect, but no calibration defined at resonance can
report it. A bandwidth-aware calibration would be a new definition, not a
correction.

**Half-passage segments stored as files.** Six files (`Gaussramp±up/down.1`,
`TanhTan_half.nl`, `TanhTan_2nd.nl`) are each half a passage — the waveform
starts or ends on resonance at full amplitude — while their headers declare
`Inversion`, 180°. They are presumably played as pairs. PULSIM calibrates
each file as the half passage its samples describe, so the header's 180° and
the file's own operation disagree, and a `flip` of $\pi$ is accepted silently.

**The NMRSIM tipping angle.** Varying the tipping angle in NMRSIM changes
neither $\gamma B_{1,\max}$ nor the inversion profile, which is what Section
6.6 implements. Whether NMRSIM uses the angle for anything else (display,
observable selection) is unknown; Section 6.6 is PULSIM's own definition and
is not claimed to reproduce NMRSIM internals.

---

## 7. Mapping of the physics to the code

**Status:** Draft completed 2026-12-04.

### 7.1 Purpose

This section is an index. Each of Sections 1–11 states its own
implementation contract, and those contracts are authoritative; the table
below only says where to look. The signatures and docstrings of every module
are in the API reference generated from the code on the documentation site.

### 7.2 Where each section lives

| Section | Modules (`PULSIM/`) | Main entry points | Tests (`tests/`) |
|---|---|---|---|
| 1. Conventions | `bloch.py`, `backend.py`, `spin_system.py` | `bloch_rotate`, `NumpyBackend(Gamma)`, `spin_system.gyro_ratio` | `test_bloch_rotate_levitt_convention`, `test_negative_gamma` |
| 2. Exact rotation | `bloch.py`, `mat_operator.py`, `backend.py`, `pulse_sequence.py` | `bloch_rotate`, `bloch_rotate_batch`, `cpu_rot`, `cpu_rot_batch`, `torch_bloch_rotate`, `TorchBackend`, `PulseSequence` | `test_bloch_rotate_correctness`, `test_torch_bloch_rotate_correctness`, `test_pulse_sequence` |
| 3. Relaxation | `bloch.py`, `pulse_sequence.py` | `relaxation_matrix`, `bloch_relax`, `affine_propagate`, `bloch_relax_rotate_batch`, `bloch_delay` | `test_relaxation`, `test_pulse_sequence_delay` |
| 4. Phase, calibration, offsets | `rf_shape.py`, `calibration.py`, `pulse_oo.py`, `bloch_siegert.py` | `RFShape.calibration`, `AreaCalibration`, `signed_integral_of`, `Pulse(..., nu1_max=)`, `RFShape.phase_profile`, `ppm_to_khz`, `nucleus_mhz` | `test_calibration`, `test_sinc_normalization`, `test_bloch_axis_labels`, `test_negative_gamma`, `test_jhl_fixture_import`; `benchmarks/compare_topspin.py` |
| 5. Sampling | `rf_shape.py` | `AnalyticShape`, `FileShape._resample` | `test_rf_shape_golden`, `test_fileshape_resample`, `test_fileshape_resample_phase` |
| 6. Adiabatic pulses | `rf_shape.py`, `calibration.py`, `metrics.py` | `HyperbolicSecant`, `Wurst`, `AdiabaticCalibration`, `NumericAdiabaticCalibration`, `resonance_crossing`, `realized_q`, `inversion_fidelity` | `test_adiabatic_calibration_all`, `test_adiabatic_flip_warning`, `test_adiabatic_sweep`, `test_hypsec_half_passage`, `test_numeric_adiabatic_calibration`, `test_resonance_crossing`, `test_tanhtan_definition`, `test_fileshape_adiabatic_q` |
| 8. Gradients | `gradients.py` | `gradient_offsets`, `uniform_positions`, `ensemble_average`, `ideal_spoil` | `test_gradients` |
| 9. Vendor files | `bruker.py`, `rf_shape.py` | `read_bruker_header`, `BrukerHeader`, `FileShape`, `VarianShape` | `test_bruker`, `test_varian_import`, `test_fileshape_adiabatic_q` |
| 10. Density matrix | `liouville.py`, `spin_system.py`, `spin_operators.py`, `relaxation.py` | `SpinSystem`, `SpinOperators`, `LiouvilleSequence`, `Delay`, `IdealPulse`, `ShapePulseSegment`, `RawShapedPulseSegment`, `SimultaneousPulses`, `Relaxation` | `test_liouville`, `test_liouville_relaxation`, `test_spin_system`, `test_simultaneous_pulses`, `test_bloch_density_equivalence`, `test_negative_gamma` |
| 11. Bloch–Siegert | `bloch_siegert.py` | `OffsetPulse`, `bs_phase`, `bs_theory`, `mirror_echo`, `equivalent_delay` | `test_bloch_siegert` |

`liouville.Delay` serves both engines: `PulseSequence` accepts it as a free
delay in the Bloch engine (Section 3), and `LiouvilleSequence` propagates it
under the static Hamiltonian (Section 10).

### 7.3 Code outside the specification

These parts of the package are tested but not specified here, either because
they add no physics of their own or because they have not been written up:

| Module | What it does | Tests |
|---|---|---|
| `simulate.py` | `sim_*` convenience functions: build, calibrate and run a pulse with Sections 2, 4 and 5 | — |
| `file_import.py` | CSV and equation import; `CompositeCSVShape` | — |
| `pulse_diagnostics.py` | first-order J evolution during a pulse (`effective_coupling_generator`) and delay optimization (`optimize_delay`) | `test_pulse_diagnostics` |
| `rf_shape.py`, `time_reversed=True` | any shape played backwards | `test_time_reversed` |
| `parallel.py` | `parallel_map` over parameter sets | `test_parallel` |
| `visualization.py`, `sequence_figure.py` | plots, animations and sequence diagrams | `test_visualization_frames`, `test_sequence_figure` |

`pulse_diagnostics.py` and `time_reversed` change the physics a user
computes and are candidates for their own sections.

---

## 8. Gradients, spatial ensembles, and spoiling

**Status:** Draft completed 2026-09-14, implemented in `PULSIM/gradients.py`.

### 8.1 The reduction to offsets

A linear field gradient adds a position-dependent longitudinal field. In the
rotating frame this is indistinguishable from a resonance offset, so a
gradient requires **no new propagator**: it is a map from position to offset
applied to the input, and an average over positions applied to the output.
The existing batched kernel already propagates many offsets in one call.

$$
\Delta f(\mathbf r)=\Delta f_0+\bar\gamma\,(\mathbf G\cdot\mathbf r)
$$

Units follow Section 1.2 without conversion: $\bar\gamma$ in
$\mathrm{kHz\,mT^{-1}}$, $\mathbf G$ in $\mathrm{mT\,m^{-1}}$, $\mathbf r$ in
$\mathrm m$, so $\mathbf G\cdot\mathbf r$ is in mT and $\Delta f$ in kHz. The
sign convention of Section 1.5 carries over unchanged: a positive
$\Delta f(\mathbf r)$ produces a positive $\Omega_z$ at that position.

The phase accumulated over an interval of constant gradient is

$$
\varphi(\mathbf r,t)=2\pi\,\bar\gamma\,(\mathbf G\cdot\mathbf r)\,t .
$$

### 8.2 Scope

**Static or piecewise-constant gradients only.** `Pulse.apply` holds its
offset array fixed for every timestep, so a gradient varying *within* one
call is not representable and is not claimed. Piecewise-constant means one
propagator call per constant segment. Supporting an arbitrary gradient
waveform requires the propagator to accept timestep-dependent offsets, i.e.
`df` of shape `(n_steps, n_positions)`; until that exists the capability
must not be advertised.

Diffusion, flow, concomitant (Maxwell) fields, gradient nonlinearity and
eddy currents are outside the model.

### 8.3 Spatial sampling and the ensemble average

The observable is the volume average, not any individual isochromat:

$$
\bar{\mathbf M}(t)=\frac{1}{V}\int_V \mathbf M(\mathbf r,t)\,d^3r
\;\approx\;
\frac{\sum_j w_j\,\mathbf M(\mathbf r_j,t)}{\sum_j w_j}.
$$

For a one-dimensional slab of thickness $L$ centered at $c$, positions are
sampled at **cell midpoints**:

$$
z_j=c+L\left(\frac{j+\tfrac12}{N}-\frac12\right),\qquad j=0,\dots,N-1 .
$$

This choice is load-bearing, not cosmetic. Over $k$ complete twists the
sampled phases are $N$-th roots of unity, so their sum is **identically
zero** whenever $N\nmid k$; complete dephasing is then exact to machine
precision rather than leaving an $\mathcal O(1/N)$ residue. Endpoint
sampling double-counts one face and does not have this property.

A consequence to be aware of when reading offsets: the sampled offsets span
$\bar\gamma|\mathbf G|L\,(1-1/N)$, not the full $\bar\gamma|\mathbf G|L$.
The slab spans the whole range; the samples sit half a cell inside each face.

### 8.4 Dephasing of a uniform slab

With transverse magnetization initially uniform over the slab and a gradient
$g$ along $z$, the continuum average is

$$
\bar M_+(t)=M_+(0)\,\frac{\sin(\pi k)}{\pi k},
\qquad
k \equiv \bar\gamma\,g\,L\,t ,
$$

where $k$ is the number of complete phase twists across the slab. The finite
midpoint sample has its own exact closed form,

$$
\bar M_x = M_x(0)\,\frac{\sin(\pi k)}{N\sin(\pi k/N)},
\qquad \bar M_y = 0 ,
$$

which tends to the continuum result as $N$ grows and is real for all $k$.
Both forms vanish at integer $k$: **one complete winding cancels exactly.**

### 8.5 Refocusing

A gradient of $+\mathbf G$ for a duration $t$ followed by $-\mathbf G$ for
the same duration returns every isochromat to its starting phase, so
$\bar{\mathbf M}$ is restored exactly. With relaxation enabled the echo
returns attenuated but undistorted: $T_2$ scales every isochromat equally
regardless of phase, so the amplitude is $e^{-2t/T_2}$ and the direction is
unchanged.

Refocusing is exact here, not second-order, because the effective field
during such a delay is purely longitudinal and therefore commutes with
$\mathbf R$ (Section 3.5).

### 8.6 Ideal spoiling is an idealization, stated separately

Setting $M_x=M_y=0$ while leaving $M_z$ untouched is **not** what a crusher
gradient does, and the two must not be conflated:

| | physical dephasing | ideal spoiling |
|---|---|---|
| bulk $\bar{\mathbf M}_\perp$ | zero at integer $k$ | zero |
| per-isochromat $\lvert M_\perp\rvert$ | **unchanged** | zero |
| recoverable by a later gradient | **yes** | no |

Physical dephasing makes transverse magnetization invisible to the receiver;
it does not destroy it. Ideal spoiling destroys it. A specification that
offered only the second would silently give the wrong answer for any
sequence containing two gradients.

### 8.7 Implementation contract

| Requirement | Function |
|---|---|
| Offsets from a linear gradient | `gradients.gradient_offsets` |
| Midpoint slab sampling | `gradients.uniform_positions` |
| Ensemble average, optionally weighted | `gradients.ensemble_average` |
| Ideal spoiling (idealization) | `gradients.ideal_spoil` |
| Free evolution over a batch of offsets | `bloch.bloch_delay` |

`gradients.py` imports nothing but NumPy, so it is available on the
base install and in Pyodide.

### 8.8 Validation requirements

Implemented in `tests/test_gradients.py`; none is a golden test.

1. A gradient of $10\ \mathrm{mT\,m^{-1}}$ at $5\ \mathrm{mm}$ gives
   $\bar\gamma\times0.05\ \mathrm{kHz}$, checked as a hand-computable number.
2. Zero gradient gives zero offset; the offset is odd about the slab center;
   a $z$-gradient is blind to $x$ and $y$ displacement.
3. The sampled offset span is $\bar\gamma gL(1-1/N)$, asserting the
   midpoint convention.
4. Slab dephasing follows the continuum $\mathrm{sinc}$ law, and matches the
   exact discrete sum of Section 8.4 to machine precision.
5. At integer twists the bulk transverse magnetization vanishes to better
   than $10^{-12}$.
6. A gradient echo refocuses exactly, verified to be genuinely dephased
   in between; under $T_2$ it returns at $e^{-2t/T_2}$ with its phase intact.
7. Physical dephasing and ideal spoiling agree on the bulk vector and
   differ completely per isochromat.
8. `ideal_spoil` zeroes both transverse components and does not mutate its
   argument.

### 8.9 Known limitations

Beyond the exclusions of Section 8.2: the ensemble is a deterministic
quadrature over positions, not a stochastic simulation, so it captures
reversible dephasing only. $T_2^{*}$ arising from static field
inhomogeneity can be modeled by supplying the corresponding offset
distribution, but irreversible loss from molecular motion cannot.

---

## 9. Vendor shape files and declared intent

**Status:** Bruker part (9.1–9.11) drafted 2026-09-15, implemented in
`PULSIM/bruker.py`. Varian/Agilent part (9.12–9.17) drafted 2026-12-04,
implemented in `VarianShape` (`PULSIM/rf_shape.py`).

### 9.1 Why the header matters

A Bruker/TopSpin shape file is not just a column of numbers. Above the
`##XYPOINTS=` block sits a header carrying the vendor's own statement of what
the pulse is for, what rotation it performs, its bandwidth factor, and — in
files written by ShapeTool — the full parameter set that generated the
waveform. PULSIM previously read the data block and discarded all of it.

This matters because one of those fields, `SHAPE_EXMODE`, is authoritative
where PULSIM was previously guessing. Section 6 of this document records a
heuristic, since deleted, that inferred adiabatic behaviour from a total
rotation above 350 degrees. That heuristic was wrong in both directions on
real files.

### 9.2 Two tiers, measured rather than assumed

Of the 205 entries in `wave/`: 203 are shape files, one is a directory, and
one (`Update_wave.info`) is not a shape file at all.

| Field group | Files | Content |
|---|---|---|
| `SHAPE_TOTROT`, `MODE`, `EXMODE`, `INTEGFAC`, `BWFAC` | 203 | universal |
| `SHAPE_TYPE`, `USER_DEF`, `REPHFAC`, `BWFAC50` | 155 | common |
| `SHAPE_PARAMETERS` | 141 | free-text design string |
| `SHL_*` | 18 | full ShapeTool design block |

Tier 1 is the first two rows: always present, always parseable. Tier 2 is the
`SHL_*` block. The specification makes no claim about fields outside these
groups.

### 9.3 Normalization is mandatory

The same semantic value occurs in four spellings in one corpus:

```
##$SHAPE_EXMODE= Excitation
##$SHAPE_EXMODE= <Excitation>
##$SHAPE_EXMODE= Excitation
##$SHAPE_EXMODE= Excitation\
```

A conforming reader must strip surrounding whitespace, a trailing
line-continuation backslash, and surrounding angle brackets, in that order.
`<>` normalizes to the empty string, which is how ShapeTool pads unused array
slots.

`##$SHAPE_EXMODE= None` is the literal string `None`, a real Bruker value
meaning "no excitation mode declared". It must not be conflated with the
field being absent.

`SHL_*` fields are not scalars. They are 16-slot arrays declared `(0..15)`
with elements on the following lines; slot 0 is the active segment and the
rest are padding. An array terminates at the next line beginning `##`,
which includes plain `##MINX=` lines, not only `##$` fields.

### 9.4 `SHAPE_EXMODE` and `SHAPE_TYPE` are different axes

```
EXMODE : Excitation 76 | None 44 | Adiabatic 44 | Inversion 10 | Universal 9
         Universal180 8 | Refocussing 4 | CompositeAdiabatic 3 | Decoupling 1 | BOP 1
TYPE   : Excitation 83 | Inversion 50 | Refocussing 18 | NoRotation 1
```

`Adiabatic`, `Decoupling` and `BOP` appear only in EXMODE; `NoRotation` only
in TYPE. The vendor separates *how a pulse works* from *what rotation it
performs*. PULSIM adopts the same separation: `RFShape.intent` labels only
the mechanism, and the rotation a pulse performs is expressed by its flip
angle, not by a label.

### 9.5 Intent is read from the file

$$
\texttt{intent} =
\begin{cases}
\texttt{"adiabatic"} & \texttt{SHAPE\_EXMODE} \in \{\texttt{Adiabatic},\ \texttt{CompositeAdiabatic}\}\\
\texttt{None} & \text{otherwise}
\end{cases}
$$

47 of the 203 files declare themselves adiabatic on this rule.

`FileShape` resolves intent by precedence: an explicit `intent=` argument
from the caller wins, so a user simulating a modified or mislabelled waveform
can contradict the file — including passing `intent=None` to clear the
file's claim. Otherwise the header decides. A file that is not a Bruker shape
file parses to an empty header and contributes no intent.

Because "the caller did not say" and "the caller said None" must be
distinguished, the default value of the argument is a sentinel rather than
`None`.

The two files that exposed the old heuristic now classify correctly from the
file alone:

| File | EXMODE | TYPE | intent | old heuristic |
|---|---|---|---|---|
| `Burbop-180.1` | BOP | Refocussing | None | adiabatic (wrong) |
| `BadCop1` | Inversion | Inversion | None | adiabatic (wrong) |
| `HypSec` | Adiabatic | Inversion | adiabatic | adiabatic |

### 9.6 Tier 2 closes the loop on the adiabatic design relations

A ShapeTool file carries both the design *inputs* and Bruker's *derived*
constants, so it is simultaneously the input and the oracle for Section 4's
design relations. For `wave/HypSec`:

| Quantity | In the file | PULSIM computes | Relative difference |
|---|---|---|---|
| `SHL_TRUNCLEV` | 1 % | (input) | — |
| `SHL_SW` | 20 Hz | (input) | — |
| `SHL_BETA` | 5.298292365610480 | $\mathrm{arccosh}(100/\text{trunclev})$ | $8.4\times10^{-16}$ |
| `SHL_MU` | 5.929443746783140 | $\pi\,\text{SW}/(2\beta)$ | $1.5\times10^{-16}$ |

Agreement is at the last bit of double precision. This is the strongest
available confirmation that PULSIM's adiabatic design relations are Bruker's.

### 9.7 `SHAPE_INTEGFAC` is a diagnostic, not ground truth

It is tempting to treat the vendor's stored integral as a cross-check on
`signed_integral_of`. Measured across the corpus, it is not one:

| Normalization used for PULSIM's integral | Files agreeing within $10^{-5}$ |
|---|---|
| by the waveform's own peak | 43 / 201 |
| by 100 | 88 / 201 |

Neither convention explains the corpus, and the two disagree in opposite
directions on different files: `zsqua005.10` matches only under
normalization by 100, `sin600.jfy` only under normalization by its own peak,
each to six digits. The likeliest reading — untested — is that the stored
value reflects the original design and is not recomputed when a file is later
rescaled, so for user-modified files it describes a waveform no longer
present in the file. Composite `.jfy` files are a separate case again:
PULSIM obtains approximately zero by phase cancellation where Bruker reports
0.63.

Implementations must expose this field for inspection and must not calibrate
from it. Conformance requires reporting the disagreement, not resolving it.

### 9.8 Consequence: adiabatic files calibrate from a supplied Q, never an assumed one

A file declaring `SHAPE_EXMODE= Adiabatic` acquires
`calibration_mode == "adiabatic"`, and area calibration is refused rather
than applied. This is a deliberate behaviour change affecting 47 files. A
chirp has no meaningful pulse-area flip angle, and the number the previous
code returned was not a number about anything.

No Bruker file stores $Q$ — the tier-2 design block holds the sweep and
truncation, not the adiabaticity — so PULSIM never assumes one for a file.
There are two ways to give an imported adiabatic pulse its amplitude:

- `FileShape(..., q_mid=Q)`: $
u_{1,\max}$ follows from $Q$ and the sweep
  rate **measured from the file's own samples** (Section 6.4). The vendor
  `HypSec` at $Q=5$, $T=2$ ms gives $4.5914$ kHz, the value of the closed
  form in Section 6.3 — an independent cross-check of the design relations
  of Section 9.6.
- `Pulse(shape, nu1_max=...)`, which is what a spectrometer does. Then
  `realized_q` returns `None` unless `q_mid` was also given: the
  adiabaticity is genuinely unknown, and `None` says so rather than
  indicating a failure.

Without either, the calibration raises, naming both. The nominal operation
used to check a flip angle (Section 6.6) is read from `SHAPE_TOTROT`.

### 9.9 Implementation contract

| Requirement | Function |
|---|---|
| Split a header into scalar and array fields | `bruker.parse_header` |
| Normalize a field value | `bruker._normalize` |
| Read a file's header | `bruker.read_bruker_header` |
| Typed access, intent, tier-2 design | `bruker.BrukerHeader` |
| Intent resolution on import | `rf_shape.FileShape.__init__` |

`bruker.py` imports only the standard library, so it is available on the base
install and under Pyodide.

### 9.10 Validation requirements

Implemented in `tests/test_bruker.py`.

1. All four observed spellings of a value normalize identically; `<>` becomes
   the empty string; the literal `None` survives as a string.
2. Array fields do not leak into the scalar mapping, and terminate on a plain
   `##` line as well as on `##$`.
3. Every one of the 203 shape files parses without raising and yields an
   exmode; `Update_wave.info` yields an empty header rather than an error.
4. A census of the corpus — 203 with an exmode, 47 adiabatic, 18 with a
   design block — asserted exactly, as a tripwire against `wave/` changing
   without anyone noticing.
5. Every tier-2 design block carries `mu`, `beta`, `sw`, `trunclev`,
   `length`, `npoints`.
6. The `HypSec` round trip of Section 9.6, to a relative tolerance of
   $10^{-12}$.
7. `FileShape` takes its intent from the file for `HypSec`, a chirp,
   `Burbop-180.1` and `BadCop1`; an explicit `intent=` overrides in both
   directions.
8. Calibrating an adiabatic file without `q_mid` raises, with a message
   naming `q_mid` and `nu1_max`; supplying `nu1_max` works and yields
   `realized_q is None`. Calibration from a supplied `q_mid` is tested
   without any vendor file in `tests/test_fileshape_adiabatic_q.py`
   (Section 6.9).

### 9.11 Not yet implemented

`SHAPE_PARAMETERS` is a free-text design string present in 141 files,
including 43 of the 47 adiabatic ones — far more than the 18 carrying a
tier-2 block:

```
Type: SmoothedChirp ; Total Sweep-Width [Hz] 100000.0 ;
Length of Pulse [usec] 500.0 ; % to be smoothed 20.0
```

Each pulse family names its parameters differently, so parsing it is a
separate piece of work and is not claimed here. It is no longer needed for
calibration: the sweep rate is measured from the samples (Section 6.4), and
$Q$ is not in the string either, so it must be supplied in any case. Parsing
it would still be useful to *record* a file's design — sweep width, length,
smoothing — for display and for checking a waveform against its stated
parameters.

### 9.12 Varian/Agilent `.RF` files

A VnmrJ shape file is a plain table. Lines starting with `#` are comments;
every other line is a row

```
phase(deg)  amplitude  duration_count  [gate]
```

The column order is the reverse of Bruker's `amplitude, phase`. The file
stores no pulse length; the length $T$ is supplied by the caller
(`duration`). A comment such as "Pulse width should be 88.8 microseconds" is
not read.

Unlike a Bruker file, a `.RF` file has no structured header. Files written by
Pbox carry descriptive comments (`TYPE`, `MODULATION adiabatic`,
`INVERTWIDTH`, `INTEGRAL`), but they are comments, not fields, and PULSIM
skips them with all other `#` lines. A `VarianShape` therefore declares no
intent: `intent` stays `None` unless the caller passes one (Section 9.14).

### 9.13 How rows become samples

`VarianShape._read` follows VnmrJ's waveform generator (OpenVnmrJ
`src/psg/wg.c`, ref. 1):

1. **Full scale.** The largest amplitude in the file, over every row, is full
   scale. Each amplitude $a_j$ becomes $100\,a_j/a_{\max}$ %, the scale of
   Bruker files, so both formats enter `FileShape` the same way. The maximum
   is usually 1023 (10-bit) but not always: `expPuls.RF` uses 4095.
2. **Duration counts.** A row with count $n_j$ becomes $n_j$ equal samples. A
   row with count 0 is not a sample; it only takes part in the full-scale
   maximum. `pbx.RF` uses such a row to run the whole pulse below full power:
   its largest played sample is 85.5 %.
3. **Gate.** A row with gate 0 has the transmitter off: its amplitude becomes
   zero, but it keeps its samples and its time. The full-scale maximum
   includes gated rows at their stored amplitude.
4. **A single row** (`square.RF`) means a constant pulse; it is repeated to
   two samples, the minimum `RFShape` accepts.

The result has $N=\sum_j n_j$ samples. From here the path is the Bruker one.
Each sample becomes $A_k e^{-i\varphi_k}$ (Section 4.3) and is held for
$\Delta t=T/N$ (Section 5.2). If `resample_to` is given, the complex samples
are resampled (Section 5.4). A row stored with phase $180^\circ$ is a
negative lobe of a real waveform; `eburp1.RF` stores E-BURP-1 [2] this way.

### 9.14 Calibration: intent must come from the caller

Since a `.RF` file declares no intent, its calibration mode is `"area"` by
default (Section 4.4). That is right for amplitude-modulated pulses
(`eburp1.RF`, `square.RF`, `rna_S888g.RF`). It is wrong for an adiabatic file
such as `wurstIR.RF`, and nothing warns: the area rule gives a number, but
the number means nothing, because an adiabatic pulse is set by its sweep
rate and $Q$, not by its area (Section 6.1). For the WURST file at 1 ms it
gives $\nu_{1,\max}=6.75$ kHz.

An adiabatic `.RF` file must be loaded with `intent="adiabatic"` and either
`q_mid` (Section 6.4) or `nu1_max` on the pulse. Marked adiabatic without
either, it raises, as a Bruker adiabatic file does (Section 9.8). With
`q_mid=5.0` the WURST file at 1 ms gives $\nu_{1,\max}=8.51$ kHz on
$^{1}$H, and $M_z\le-0.996$ from $-40$ to $+40$ kHz. This agrees with the
file's comment `INVERTWIDTH 82.10`, read as bandwidth times length.

### 9.15 Implementation contract

| Requirement | Function |
|---|---|
| Read rows, skip `#` comments, swap to `amplitude, phase` | `rf_shape.VarianShape._read` |
| Full scale from the largest amplitude of every row | `rf_shape.VarianShape._read` |
| Expand duration counts; drop count-0 rows; zero gated rows | `rf_shape.VarianShape._read` |
| Phasor, resampling, intent precedence, calibration | inherited from `rf_shape.FileShape` |

### 9.16 Validation requirements

Implemented in `tests/test_varian_import.py`. The six fixtures in
`tests/fixtures/varian/` are copied unchanged from OpenVnmrJ (Apache-2.0,
licence file alongside), so the tests run from a clean clone. Expected values
are computed from the rows by a parser independent of `VarianShape`.

1. Every fixture builds, declares no intent and gives finite samples.
2. `eburp1.RF`: the columns are swapped into `amplitude, phase` and scaled by
   1023; rows with phase $180^\circ$ are negative lobes of a real waveform;
   the waveform matches the analytic `eburp1` within 3 % of its maximum
   (measured: 1.7 %; the file keeps three decimals).
3. `wurstIR.RF`: counts of 2 expand, so the sample count is $\sum_j n_j$.
4. `rna_S888g.RF`: the four gated rows at full stored amplitude are kept as
   zero-amplitude samples; the other rows are unchanged.
5. `pbx.RF`: the count-0 row sets full scale but is not a sample, so the
   largest played sample stays below 100 %.
6. `expPuls.RF`: full scale is the file's own maximum, 4095, not 1023.
7. `square.RF`: one row becomes a two-sample constant.
8. `wurstIR.RF` is area-calibrated by default; marked adiabatic it raises
   without `q_mid` and calibrates with it.

### 9.17 Known limitations

- The phase sign follows the Bruker convention of Section 4.3. It is
  confirmed only for files with 0/180° phases, where the sign does not
  matter; for continuously phase-modulated files (`wurstIR.RF`, `pbx.RF`)
  it is unverified against VnmrJ (Section 4.9). A reversed sign reverses
  the sweep direction of an adiabatic pulse.
- Duration counts are rounded to integers.
- The Pbox comments (`MODULATION`, `INVERTWIDTH`, `INTEGRAL`) are not parsed.
  Reading `MODULATION adiabatic` as an intent would remove the silent area
  calibration of Section 9.14; it is not done because those lines are
  comments, and their format is not specified.
- The rules of Section 9.13 are taken from `wg.c` and checked on six files,
  not on a full VnmrJ shape library.

## References for Section 9

1. OpenVnmrJ, `src/psg/wg.c` (waveform generator), Apache License 2.0,
   <https://github.com/OpenVnmrJ/OpenVnmrJ>.
2. H. Geen and R. Freeman, “Band-selective radiofrequency pulses,”
   *Journal of Magnetic Resonance* **93**, 93–141 (1991).

## 10. Density-matrix engine

**Status:** Draft completed 2026-12-03. Describes the engine implemented in
`PULSIM/liouville.py`, `PULSIM/spin_operators.py`, `PULSIM/spin_system.py`
and `PULSIM/relaxation.py`.


### 10.1 Scope

The Bloch engine of Sections 1-3 follows a single uncoupled spin as a
classical vector. Scalar coupling between spins has no classical-vector
description, so coupled spins are simulated with a density operator instead.
The engine models

- $n$ spin-1/2 nuclei, each with its own nucleus label (and therefore its own
  signed gyromagnetic ratio) and its own resonance offset;
- scalar coupling in the weak-coupling limit, through its secular $I_zS_z$
  term only;
- shaped, ideal (instantaneous) and directly specified RF pulses, on one
  channel or on several channels at the same time;
- free evolution between pulses;
- optional phenomenological $T_1$ and $T_2$ relaxation of each product
  operator.

Strong coupling (the non-secular flip-flop part of the scalar coupling),
dipolar coupling, chemical exchange, chemical-shift anisotropy,
cross-relaxation and the NOE are outside the model.

Despite the module name `liouville.py`, the engine does not work in Liouville
space. It solves the Liouville-von Neumann equation (Section 10.7) in Hilbert
space: the density operator is a $2^n\times 2^n$ matrix, and each step applies a unitary propagator to it. There is no
vectorized density operator and no relaxation superoperator; relaxation
(Section 10.9) acts on the expansion coefficients of the density operator
instead.

For a single uncoupled spin the two engines describe the same physics and must
give the same results (Section 10.11). The density-matrix engine uses the sign
conventions of Section 1: the sense of rotation (Section 1.10, item 2), the
complex RF convention (item 1) and the signed offset (item 3).

### 10.2 Units

The engine uses the canonical units of Section 1.2 with two exceptions,
offsets and scalar couplings, described below the table.

| Quantity | Unit | Where it enters |
|---|---:|---|
| Time: delays, pulse durations, sample interval, $T_1$, $T_2$, `max_step` | ms | `Delay`, `IdealPulse`, `RFShape.dt`, `Relaxation` |
| Resonance offset | rad ms$^{-1}$, or kHz | `SpinSystem(offsets=...)`, or `SpinSystem(offsets_khz=...)` |
| Scalar coupling | Hz | `SpinSystem(couplings=...)` |
| Reduced gyromagnetic ratio, signed | kHz mT$^{-1}$ | `GYRO_RATIOS`, `gyro_ratio()`; `Pulse.Gamma` for shaped pulses |
| Shaped-pulse RF field (complex) | mT | `Pulse.calibrated_rf()` |
| Directly specified RF (complex) | rad ms$^{-1}$ | `RawShapedPulseSegment(rf=...)` |
| Flip angle and RF phase | rad | `IdealPulse(flip, phase)`, `Pulse.axis` |
| Equilibrium magnetization per spin | dimensionless | `Relaxation(M0=...)` |

**Offsets.** The Bloch engine takes a resonance offset as a cyclic frequency
in kHz (Section 1.5) and forms the angular frequency itself. `SpinSystem`
accepts either form: `offsets_khz=` in kHz, the unit of the Bloch engine, or
`offsets=` as an angular frequency in rad ms$^{-1}$, the interface of PULSIM
1.0.0. An offset of $\Delta f$ kHz is $2\pi\,\Delta f$ rad ms$^{-1}$;
`offsets_khz` is converted once, in `SpinSystem.__init__`, so
`SpinSystem.offsets` and the Hamiltonian (Section 10.4) always hold
rad ms$^{-1}$. Exactly one of the two must be given. `offsets_khz=` follows
the rule of Section 1.9 that offsets are given in kHz and is the one to use in
new code; `offsets=` is kept so that existing scripts keep working. A value in
kHz passed to `offsets=` is still not detected: the simulation then runs with
an offset smaller by a factor of $2\pi$.

**Couplings are converted once.** Scalar couplings are given in Hz, the unit
in which they are normally reported, and divided by 1000 inside
`_static_hamiltonian` (`liouville.py`). This is the only implicit unit
conversion in the engine.

The duration of an `IdealPulse` cancels from its propagator (Section 10.5); it
is kept only to give the pulse a nominal length on a sequence diagram.

### 10.3 Operator basis and the density operator

**Single-spin operators.** Each spin-1/2 is described by the three Cartesian
operators, one half of the Pauli matrices, and the identity:

$$
I_x=\frac{1}{2}\begin{pmatrix}0&1\\1&0\end{pmatrix},\qquad
I_y=\frac{1}{2}\begin{pmatrix}0&-i\\i&0\end{pmatrix},\qquad
I_z=\frac{1}{2}\begin{pmatrix}1&0\\0&-1\end{pmatrix},\qquad
E=\begin{pmatrix}1&0\\0&1\end{pmatrix}.
$$

**Embedding in the n-spin space.** An operator acting on spin $i$ alone is
the Kronecker product of identities with that operator in position $i$.
Spin 0 is the leftmost factor:

$$
A^{(i)}=\underbrace{E\otimes\cdots\otimes E}_{i}\otimes A\otimes\underbrace{E\otimes\cdots\otimes E}_{n-1-i},\qquad i=0,1,\dots,n-1.
$$

**Product operators.** A product of $k$ single-spin operators on different
spins carries a leading factor $2^{k-1}$, following Sørensen et al.:

$$
P=2^{k-1}\,A_1^{(i_1)}A_2^{(i_2)}\cdots A_k^{(i_k)},\qquad\text{e.g. }2I_xS_z,\ 4I_xS_zK_z.
$$

With this factor every product operator has the same norm, so a density
operator equal to any one of them reads 1 for that operator (see Observables below).
Operators are addressed by name: spins are labelled I, S, K, L, M, N in
order, and `SpinOperators` accepts `'2IxSz'` or `'IxSz'`. A name without its
coefficient is computed with the coefficient and a warning says so; a name
with the wrong coefficient raises an error.

**The density operator.** $\sigma$ is the deviation density operator: the
identity part, which no Hamiltonian or relaxation step in Sections 10.4–10.9
changes, is left out. The engine does not choose the initial state; the
caller supplies it, typically a sum of $I_z$ operators or a single product
operator.

**Observables.** The expectation value of a product operator $A$ is
normalized by the norm of $A$:

$$
\langle A\rangle=\frac{\operatorname{Tr}(A^{\dagger}\sigma)}{\operatorname{Tr}(A^{\dagger}A)}=\frac{\operatorname{Tr}(\sigma A)}{\operatorname{Tr}(AA)},
$$

where the two forms agree because every operator `SpinOperators` can name, a
Cartesian component or a product of them, is Hermitian ($A^{\dagger}=A$); the
code uses the first. With this normalization, for a single uncoupled spin
starting from $I_z$, the expectation values of $I_x$, $I_y$ and $I_z$ are the 
Bloch magnetization components $M_x$, $M_y$, $M_z$ with $M_0=1$. 
The transverse magnitude of one spin, named
`'|Ixy|'`, is

$$
|I_{xy}|=\sqrt{\langle I_x\rangle^2+\langle I_y\rangle^2}.
$$

### 10.4 Free-evolution Hamiltonian: offsets and weak scalar coupling

Between pulses, and as the static part of every finite pulse (Section 10.5),
each spin precesses at its offset and each coupled pair evolves under the
secular part of the scalar coupling:

$$
H_{\mathrm{free}}=\sum_{i}\Omega_i\,I_z^{(i)}+\sum_{(i,j)}\pi J_{ij}\,\bigl(2I_z^{(i)}I_z^{(j)}\bigr),
$$

where $\Omega_i$ is the offset of spin $i$ in rad ms$^{-1}$ (Section 10.2) and
$J_{ij}$ is the coupling in kHz, the value given in Hz divided by 1000. The
coupling term is written as the code builds it, $\pi J_{ij}$ times the
two-spin product operator of Section 10.3. The second sum runs over the pairs
listed in `SpinSystem(couplings=...)`, each given once in either order.
`SpinSystem` refuses a pair given in both orders, which would otherwise be
added twice and evolve at twice its coupling, a spin coupled to itself, and a
spin index outside the system.

**Signs.** With the propagator of Section 10.7, a positive offset turns $I_x$
towards $I_y$,

$$
I_x\;\xrightarrow{\;\Omega t\,I_z\;}\;I_x\cos\Omega t+I_y\sin\Omega t,
$$

the same sense as the Bloch engine for a positive $\Delta f$ (Section 1.8,
item 3), and in-phase magnetization evolves into antiphase as

$$
I_x\;\xrightarrow{\;2\pi J t\,I_zS_z\;}\;I_x\cos(\pi J t)+2I_yS_z\sin(\pi J t).
$$

`Delay(include_offset=False)` drops the offset sum and keeps the coupling,
for a delay over which the offsets are taken as refocused.

### 10.5 RF Hamiltonians: shaped, ideal, and raw pulses

Every pulse adds an RF term on the spins of one channel $c$ (Section 10.6).
The three segment types differ in where the RF comes from and in whether
$H_{\mathrm{free}}$ acts during the pulse.

**Shaped pulses.** `ShapePulseSegment` takes a calibrated `Pulse`, the same
object the Bloch engine uses, so its RF amplitude follows the same calibration
(Section 6 for adiabatic pulses; Section 4 once drafted). Over the $k$-th
sample, of length $\Delta t$ equal to the shape's sample interval, the
Hamiltonian is constant:

$$
H_k=H_{\mathrm{free}}+2\pi\bar\gamma\sum_{i\in c}\bigl(B_{x,k}\,I_x^{(i)}+B_{y,k}\,I_y^{(i)}\bigr),\qquad B_{x,k}+iB_{y,k}=B_{1,k}\,e^{i\phi},
$$

where $B_{1,k}$ is the calibrated complex RF field in mT
(`Pulse.calibrated_rf()`), $\phi$ is the phase of `Pulse.axis`, and
$\bar\gamma$ is the pulse's own `Pulse.Gamma`. Offsets and couplings act
throughout the pulse.

**Ideal pulses.** `IdealPulse` is a rotation with no free evolution during it.
Its Hamiltonian acts for a nominal duration $\tau$, and $\tau$ cancels from the
propagator:

$$
H=\frac{\theta}{\tau}\sum_{i\in c}\bigl(\cos\phi\,I_x^{(i)}+\sin\phi\,I_y^{(i)}\bigr),\qquad
U=\exp\Bigl[-i\theta\sum_{i\in c}\bigl(\cos\phi\,I_x^{(i)}+\sin\phi\,I_y^{(i)}\bigr)\Bigr],
$$

where $\theta$ is the flip angle and $\phi$ the phase, both in radians.
Leaving $H_{\mathrm{free}}$ out is what makes the pulse ideal; including it
would turn the pulse into a finite hard pulse of length $\tau$.

**Directly specified RF.** `RawShapedPulseSegment` takes the RF already as a
nutation rate in rad ms$^{-1}$, sample by sample, and applies it without
calibration:

$$
H_k=H_{\mathrm{free}}+\sum_{i\in c}\bigl(\omega_{x,k}\,I_x^{(i)}+\omega_{y,k}\,I_y^{(i)}\bigr),
$$

where $\omega_{x,k}+i\omega_{y,k}$ is the $k$-th entry of `rf`. It is meant
for RF described by a measured field strength rather than by a target flip
angle.

**Sense of rotation.** All three give the rotation sense of Section 1.8,
items 1 and 2:

$$
I_z\;\xrightarrow{\;(\pi/2)_x\;}\;-I_y,\qquad I_z\;\xrightarrow{\;(\pi/2)_y\;}\;+I_x.
$$

The same holds for a nucleus with negative $\bar\gamma$, by the convention of
Section 1.10, item 5. For a shaped pulse the calibration divides by
$\bar\gamma$ (`Pulse.b1_max` is `nu1_max / Gamma`), so $B_1$ comes out
negative and $2\pi\bar\gamma B_1$ stays positive; ideal and raw pulses carry
no $\bar\gamma$ at all.

### 10.6 Channels

A channel is the set of spins that one RF field acts on. Spins are grouped by
their reduced gyromagnetic ratio: `SpinSystem.channel(key)` returns every spin
whose $\bar\gamma$ matches `key`, given either as a nucleus label or as a
value in kHz mT$^{-1}$, to within $10^{-6}$ kHz mT$^{-1}$. A shaped pulse
finds its channel through its own `Pulse.Gamma`, so it reaches its spins as
long as that value agrees with `GYRO_RATIOS` to this tolerance. A key that
matches no spin raises `ValueError`.

Three consequences follow.

- All spins of one nucleus are irradiated together. The engine has no notion
  of a pulse that reaches one $^{1}$H but not another; selectivity among spins
  of the same nucleus comes only from their offsets, through a shaped pulse of
  limited bandwidth.
- `IdealPulse(channel=None)`, the default, acts on every spin of the system.
  This is what a non-selective homonuclear pulse needs, but in a
  heteronuclear system it is almost always a missing argument;
  `LiouvilleSequence` warns when it finds one.
- `RawShapedPulseSegment` has no default: its channel must be given.

### 10.7 Propagation

The density operator evolves under the Liouville–von Neumann equation

$$
\frac{d\sigma}{dt}=-i\,[H(t),\sigma].
$$

Every segment describes its evolution as a sequence of pairs
$(H_k,\Delta t_k)$, with $H_k$ constant over $\Delta t_k$; a `Delay` is a
single pair however long it is. For a constant Hamiltonian the equation is
solved exactly,

$$
U_k=\exp(-iH_k\,\Delta t_k),\qquad \sigma\;\leftarrow\;U_k\,\sigma\,U_k^{\dagger},
$$

and the pairs are applied in order, segment by segment. Without relaxation
the result is therefore exact for a Hamiltonian that is piecewise constant on
the segments' sample grid; how well that grid represents a continuous
waveform is a question of sampling, not of propagation (roadmap item 5).
$U_k$ is computed with `scipy.linalg.expm`, and $U_k^{\dagger}$ as its
conjugate transpose. `LiouvilleSequence.propagate` is the only place where
propagators are formed and applied; the segment classes only describe their
Hamiltonians.

### 10.8 Simultaneous pulses on several channels

`ShapePulseSegment`s placed one after another run in sequence: a pair of them
lasts the sum of both durations, and each channel's spins evolve freely while
the other channel is pulsed. On a spectrometer, pulses on different channels
can overlap in time. `SimultaneousPulses` places all of their RF terms in one
Hamiltonian:

$$
H(t)=H_{\mathrm{free}}+\sum_{p}2\pi\bar\gamma_p\sum_{i\in c_p}\bigl(B_{x,p}(t)\,I_x^{(i)}+B_{y,p}(t)\,I_y^{(i)}\bigr),
$$

where the sum runs over the pulses $p$, each on its own channel $c_p$, and
$B_{x,p}(t)+iB_{y,p}(t)$ is the calibrated field of pulse $p$ as in Section
10.5, zero outside that pulse. Two pulses on the same channel are refused with
`ValueError`; pulses on one channel run one after the other in separate
segments.

**Alignment.** The segment lasts as long as its longest pulse, $T$. A shorter
pulse of length $T_p$ switches on at

$$
t_p=\begin{cases}0 & \texttt{align="left"},\\ (T-T_p)/2 & \texttt{align="center"}\ \text{(default)},\\ T-T_p & \texttt{align="right"},\end{cases}
$$

so the pulses start together, are centred on each other (a pair of
$180^\circ$ pulses), or end together (the last $90^\circ$ pair of an INEPT).

**Time grid.** The intervals over which $H(t)$ is held constant are bounded by
the union of every pulse's sample boundaries within $[0,T]$, rounded to
$10^{-12}$ ms. On each interval each pulse contributes the sample it is in,
or nothing. No sample is resampled or split unevenly, so the segment is exact
for piecewise-constant RF in the sense of Section 10.7.

### 10.9 Phenomenological relaxation

Relaxation is optional. It is attached as
`LiouvilleSequence(..., relaxation=Relaxation(T1, T2, M0))`; without it, or
with every relaxation time set to `None`, propagation follows Section 10.7
exactly, through an early return rather than through a decay factor that
happens to equal one.

**Model.** The density operator is expanded in the $4^n$ Kronecker products
$P_k$ of the Pauli matrices $E$, $X$, $Y$, $Z$ (twice the operators of
Section 10.3, together with the identity), which are orthogonal under the
trace:

$$
\sigma=\sum_k c_k\,P_k,\qquad c_k=\frac{\operatorname{Tr}(P_k\,\sigma)}{2^n}.
$$

Each basis operator decays at a rate built from its own factors,

$$
R_k=\sum_{i}r_i(k),\qquad
r_i(k)=\begin{cases}0 & \text{factor } E \text{ on spin } i,\\ 1/T_{2,i} & \text{factor } X \text{ or } Y,\\ 1/T_{1,i} & \text{factor } Z,\end{cases}
$$

so $I_x$ decays at $1/T_2$, $I_z$ at $1/T_1$, and $2I_zS_y$ at
$1/T_{1,I}+1/T_{2,S}$. Longitudinal terms relax towards thermal equilibrium
and all others towards zero:

$$
\sigma_{\mathrm{eq}}=\sum_i M_{0,i}\,I_z^{(i)},\qquad
c_k(t+\tau)=c_{k,\mathrm{eq}}+\bigl(c_k(t)-c_{k,\mathrm{eq}}\bigr)\,e^{-R_k\tau},
$$

where $c_{k,\mathrm{eq}}$ are the coefficients of $\sigma_{\mathrm{eq}}$. The
identity has rate zero, so the trace of $\sigma$ is preserved. A relaxation
time of `None` means infinite; zero or a negative value raises `ValueError`.
$T_1$, $T_2$ and $M_0$ may each be one value for every spin or one value per
spin.

**Equilibrium.** $M_0$ defaults to 1 for every spin, whatever its nucleus. A
$^{1}$H and a $^{13}$C therefore relax towards the same equilibrium unless
`M0` is given per spin; to model the thermal polarization of each nucleus,
`M0` must be set explicitly, for example in proportion to each spin's
$\bar\gamma$. The default is kept on purpose: with every spin normalized to
$\langle I_z\rangle=1$ at equilibrium, results for different nuclei read on
the same scale (Section 10.12).

**Splitting with coherent evolution.** Relaxation and coherent evolution are
combined by Strang splitting. Each pair $(H_k,\Delta t_k)$ is divided into
$m=\lceil\Delta t_k/\delta_{\max}\rceil$ substeps of length
$\delta=\Delta t_k/m$, and each substep is

$$
\sigma\;\leftarrow\;\mathcal R_{\delta/2}\Bigl[\,U\,\mathcal R_{\delta/2}[\sigma]\,U^{\dagger}\Bigr],\qquad U=\exp(-iH_k\,\delta),
$$

where $\mathcal R_{\tau}$ is the closed-form decay above and $\delta_{\max}$
is `max_step` (default 0.05 ms; `None` disables the subdivision). The step is
second-order accurate in $\delta$, and $U$ is exponentiated once per pair, not
once per substep. Subdivision is needed because the two parts do not commute
once spins are coupled: the coupling moves amplitude between operators of
different rate, for example from $I_x$ at $1/T_2$ into $2I_yS_z$ at
$1/T_2+1/T_1$, so a long delay taken in one step is visibly wrong, even with
$T_1=T_2$.

### 10.10 Implementation contract

The density-matrix engine shall obey the following rules:

- Matrices are double-precision complex, in Hilbert space, with spin 0 as the
  leftmost Kronecker factor.
- Segments only describe their evolution as pairs $(H_k,\Delta t_k)$ with
  $H_k$ constant over $\Delta t_k$; propagators are formed and applied only
  in `LiouvilleSequence.propagate`.
- Offsets are held as angular frequencies in rad ms$^{-1}$, given either so
  (`offsets=`) or in kHz (`offsets_khz=`, converted once in `SpinSystem`);
  couplings are converted from Hz to kHz once, in `_static_hamiltonian`;
  gyromagnetic ratios come signed from `gyro_ratio()`.
- Each coupling pair is given once, between two different spins of the
  system; `SpinSystem` raises otherwise.
- A $k$-spin product operator carries the factor $2^{k-1}$; a name without it
  is computed with it and warns, and a name with a different coefficient
  raises.
- Shaped pulses take their RF from `Pulse.calibrated_rf()`, the same
  calibrated field the Bloch engine uses.
- `IdealPulse` contains no offset or coupling terms.
- `SimultaneousPulses` refuses two pulses on one channel and builds its time
  grid from the pulses' own sample boundaries, without resampling.
- With no relaxation attached, or with every relaxation time `None`,
  propagation takes the unitary path of Section 10.7 unchanged.
- With relaxation attached, every step is Strang-split and no substep is
  longer than `max_step`.

### 10.11 Validation requirements

Section 10 is satisfied only if all of the following hold.

1. On a single uncoupled spin, a `Delay`, an `IdealPulse` of either phase and
   a `RawShapedPulseSegment` reproduce the closed-form (Rodrigues) rotation
   (`tests/test_liouville.py`).
2. A `ShapePulseSegment` reproduces the Bloch engine's `Pulse.apply` for the
   same calibrated pulse at several offsets (`tests/test_liouville.py`), and
   the density-matrix and Bloch descriptions agree for a hard and a shaped
   pulse (`tests/test_bloch_density_equivalence.py`).
3. A coupling-only delay takes $I_x$ into $2I_yS_z$ as in Section 10.4
   (`tests/test_liouville.py`).
4. A composed sequence of pulses and delays preserves
   $\operatorname{Tr}(\sigma\sigma^{\dagger})$ and the Hermiticity of
   $\sigma$ (`tests/test_liouville.py`).
5. Shaped and ideal pulses act only on their own channel
   (`tests/test_liouville.py`).
6. `SimultaneousPulses` with one pulse equals a `ShapePulseSegment`; without
   coupling each spin evolves as if pulsed alone; a hard pair with coupling
   equals one exponential of the full Hamiltonian; the segment lasts as long
   as its longest pulse; two pulses on one channel and an unknown `align` are
   refused (`tests/test_simultaneous_pulses.py`).
7. With no relaxation the result is bit-for-bit unchanged; $T_2$ decay and
   $T_1$ recovery match the closed form, including the inversion-recovery
   null at $t=T_1\ln 2$; $T_1$ and $T_2$ act only on their own operators; a
   multi-spin operator decays at the sum of its factors' rates; the identity
   component and the trace are preserved; the long-time limit is
   $\sigma_{\mathrm{eq}}$; one uncoupled spin matches the Bloch engine; the
   Strang step is second order; an uncoupled delay needs one step while a
   long coupled delay needs subdivision, even with $T_1=T_2$; times may be
   given per spin; invalid times and `max_step` raise
   (`tests/test_liouville_relaxation.py`).
8. `SpinSystem(offsets_khz=...)` equals `offsets=` times $2\pi$, reproduces
   the Bloch engine's `Pulse.apply` at the same offsets in kHz without any
   conversion by hand, and refuses both or neither of the two arguments
   (`tests/test_spin_system.py`).
9. `SpinSystem` refuses a coupling pair given in both orders, a spin coupled
   to itself and a coupling to a spin outside the system
   (`tests/test_spin_system.py`).
10. For $^{1}$H, $^{13}$C and $^{15}$N, a calibrated pulse has a positive
    nutation rate, and a $90^\circ$ pulse of phase $x$ or $y$ turns $I_z$ as
    in Section 1.8 in the Bloch engine, through `ShapePulseSegment` and
    through `IdealPulse` (`tests/test_negative_gamma.py`).

Not yet covered by a test:

- a value in kHz passed by mistake to `offsets=` instead of `offsets_khz=`
  (it cannot be told apart from a value in rad ms$^{-1}$, Section 10.2);


### 10.12 Known limitations

- Weak coupling only. The flip-flop part of the scalar coupling is absent, so
  strongly coupled homonuclear spins are not described correctly.
- No chemical exchange, chemical-shift anisotropy, dipolar coupling,
  cross-relaxation or NOE.
- Relaxation is phenomenological: rates are attached to operators and added,
  not derived from a relaxation mechanism, and there is no cross-correlation.
- Cost grows quickly with the number of spins. Matrices are
  $2^n\times 2^n$, and the relaxation basis holds $4^n$ of them, that is
  $16^n$ complex numbers, about 270 MB at $n=6$. The engine is meant for a
  few spins.
- Spins of one nucleus can be told apart by a pulse only through their
  offsets (Section 10.6).

**Open decisions**, to be settled after Section 10 is reviewed:

1. RESOLVED (2026-12-03). Offsets may be given in kHz with `offsets_khz=`,
   as in the Bloch engine; `offsets=` in rad ms$^{-1}$ is kept for
   compatibility with PULSIM 1.0.0 (Section 10.2). The spin-system widgets
   of both notebooks take offsets in kHz.
2. RESOLVED (2026-12-03). $M_0$ keeps its default of 1 for every nucleus, so
   every spin is normalized to $\langle I_z\rangle=1$; the thermal ratio is
   modelled by giving `M0` per spin (Section 10.9).
3. RESOLVED (2026-12-03). `SpinSystem` refuses a coupling pair given in both
   orders, a self-coupling and an out-of-range index (Section 10.4).
4. RESOLVED (2026-12-03). A calibrated pulse nutates in the same sense for
   both signs of $\bar\gamma$, following Levitt's convention (Section 1.10,
   item 5).
5. RESOLVED (2026-12-03). `SpinOperators.expectation` uses the general form
   $\operatorname{Tr}(A^{\dagger}\sigma)/\operatorname{Tr}(A^{\dagger}A)$, so
   it stays correct if non-Hermitian operators such as $I^{\pm}$ are added;
   for every operator it can name today the result is unchanged
   (Section 10.3).

## References for Section 10

1. O. W. Sørensen, G. W. Eich, M. H. Levitt, G. Bodenhausen and R. R. Ernst,
   “Product operator formalism for the description of NMR pulse experiments,”
   *Progress in Nuclear Magnetic Resonance Spectroscopy* **16**, 163–192
   (1983).

---

## 11. Bloch–Siegert phase of frequency-shifted pulses

**Status:** Draft completed 2026-12-04. Describes `PULSIM/bloch_siegert.py`,
used by module 2 of `PULSIM_extension.ipynb` and by
`tutorials/tutorial_bloch_siegert.py`.

### 11.1 Scope

A selective pulse played away from the carrier also acts on the spins it does
not excite. While the pulse is on, those spins precess about an effective field
slightly larger than their offset, and they leave the pulse with an extra
phase $\phi_{\mathrm{BS}}$. This is the transient, generalized Bloch–Siegert
effect described by Emsley and Bodenhausen [2].

It is not the original Bloch–Siegert shift [1], which comes from the
counter-rotating component of a linearly polarized RF field. PULSIM represents
the RF as a single field rotating at the carrier frequency (the complex $B_1$
of Section 1.4), so that shift is outside the model.

This section covers the definition of $\phi_{\mathrm{BS}}$ (11.2),
frequency-shifted pulses (11.3), two closed-form estimates (11.4), offsets the
pulse excites (11.5) and compensation (11.6). Everything runs in the Bloch
engine without relaxation. Offsets are in kHz, times in ms and phases in
degrees.

### 11.2 Definition: measured against a delay

PULSIM does not compute $\phi_{\mathrm{BS}}$ from a formula; it measures it.
At each offset $\Delta f$ the sequence is run from $\mathbf M=\hat x$, and
separately a delay of the same total length $T_{\mathrm{tot}}$ is run from the
same state. $\phi_{\mathrm{BS}}$ is the transverse phase of the first relative
to the second:

$$
\phi_{\mathrm{BS}}(\Delta f)=
\arg\frac{\left(M_x+iM_y\right)_{\text{sequence}}}
{\left(M_x+iM_y\right)_{\text{delay }T_{\mathrm{tot}}}} .
$$

Free precession at $\Delta f$ is the same in both runs and cancels, so only the
rotation caused by the RF field remains. `bs_phase(elements, df_khz)` accepts
any list of pulses and delays; the result is a Bloch–Siegert phase only at
offsets that none of the pulses excites (Section 11.5).

The argument lies in $(-180^\circ,180^\circ]$. Close to the pulse
$|\phi_{\mathrm{BS}}|$ exceeds $180^\circ$, so the phase is unwrapped along the
offset axis, separately on each side of the first pulse's frequency, starting
far from the pulse, where the phase is small, and moving toward it
(`unwrap_from_far`).

### 11.3 Frequency-shifted pulses

`OffsetPulse(shape, flip, axis, backend, offset_khz, align)` is a `Pulse`
whose waveform carries the phase ramp of Section 4.6,

$$
B_{1,k}\;\longrightarrow\;B_{1,k}\,e^{\,i2\pi\nu_p(t_k-aT)},
\qquad t_k=\left(k+\tfrac12\right)\Delta t,
$$

with $\nu_p$ = `offset_khz`, $T$ the pulse length and $a$ = `align` the point
where the ramp is zero: 0 the start, 0.5 the centre (default), 1 the end. This
is the meaning of Bruker's `SPOAL`. The ramp is evaluated at the midpoint of
each step, the time the step stands for. The amplitude is calibrated as for
the same pulse on resonance (Section 4.4); only the phase changes. The pulse
acts on the spins at $\Delta f=\nu_p$ for both signs of $\bar\gamma$
(Section 4.5).

### 11.4 Closed-form estimates

In the frame rotating with the pulse, a spin at $\Delta f$ sits at
$D=\Delta f-\nu_p$. While the pulse is on it precesses about an effective
field of magnitude $\sqrt{D^2+\nu_1(t)^2}$ instead of $|D|$. If the
magnetization follows the effective field adiabatically, the extra phase is

$$
\phi_{\mathrm{BS}}^{\mathrm{int}}=\operatorname{sgn}(D)\,360^\circ
\int_0^{T}\left(\sqrt{D^2+\nu_1(t)^2}-|D|\right)dt ,
$$

and for $|D|\gg\nu_1$, expanding the square root,

$$
\phi_{\mathrm{BS}}^{\mathrm{approx}}=\operatorname{sgn}(D)\,360^\circ\,
\frac{1}{2|D|}\int_0^{T}\nu_1(t)^2\,dt ,
$$

with $\nu_1(t)=|\bar\gamma|\,|B_1(t)|$ and $D$ in kHz and $t$ in ms.
`bs_theory(elements, df_khz, nucleus)` evaluates both as sums over the steps
of the calibrated waveform, adding the contribution of every pulse in
`elements` with its own $D$.

**Sign.** The shift always pushes the spin away from the pulse frequency: a
spin below the pulse ($D<0$) gains a negative phase, a spin above it a
positive one. On PULSIM's offset axis free precession at $\Delta f>0$ gives a
positive phase for every nucleus (Section 4.6), and a shifted pulse acts at
$+\nu_p$ for both signs of $\bar\gamma$ (Section 11.3). The sign is therefore
$\operatorname{sgn}(D)$ alone and does not depend on the sign of $\bar\gamma$.

**Accuracy.** Because $\sqrt{D^2+x}-|D|\le x/(2|D|)$, the approximation is
always larger in magnitude than the integral. Neither is exact, and the
measured phase of Section 11.2 is the reference. For a Q3 Gaussian-cascade
$180^\circ$ pulse (0.35 ms, 500 points, $\nu_{1,\max}=9.44$ kHz) on C′ at
176 ppm, $^{13}$C at 600 MHz:

| Spin | $D$ (kHz) | measured | integral | approx |
|---|---:|---:|---:|---:|
| 0 ppm | −26.56 | −65.8° | −64.2° | −65.3° |
| 56 ppm (C$\alpha$) | −18.11 | −97.4° | −92.3° | −95.8° |
| 100 ppm | −11.47 | −158.0° | −138.8° | −151.3° |

Both estimates approach the measurement as $|D|$ grows; closer to the pulse
the integral falls behind faster than the approximation.

### 11.5 Excited offsets

A spin the pulse excites does not acquire a Bloch–Siegert phase; its phase
after the pulse is that of the excitation. `bs_phase` therefore also runs the
sequence from $\mathbf M=\hat z$ and flags as `excited` every offset where
$M_z<1-\varepsilon$, with $\varepsilon$ = `excited_tol` = 0.01. At those
offsets $\phi_{\mathrm{BS}}$ is returned as NaN. `bs_theory` does not mask;
the caller applies the same flags. For the Q3 pulse of Section 11.4, on a
0–200 ppm grid, every offset from 117.5 ppm upward is excited.

### 11.6 Compensation

The two compensation functions return phase errors, so that a method can be
checked rather than assumed.

**Method 1: the mirror echo** (`mirror_echo(pulse, df_khz, echo_half,
refocus)`). The identical pulse is placed at the mirror position of an echo,
pulse – $d$ – $180^\circ$ – $d$ – pulse. The refocusing pulse inverts the
phase gained before it, and the second pulse adds the same
$\phi_{\mathrm{BS}}$, so the two cancel. The reference is the same echo with
delays of the pulse length in place of the pulses. The function returns the
error with the first pulse alone (`one`) and with both (`two`). For the Q3
pulse over the C$\alpha$ band (40–70 ppm), $d=0.5$ ms and a 1 µs hard
$180^\circ$ pulse: `one` lies between 85.5° and 110.5°, `two` stays below
0.20°.

**Methods 2 and 3: equivalent delay and phase**
(`equivalent_delay(pulse, df_band_khz)`). Over a band far from the pulse,
$\phi_{\mathrm{BS}}$ is close to a straight line in offset,

$$
\phi_{\mathrm{BS}}(\Delta f)\approx\phi_c+360^\circ\,t_{\mathrm{eq}}
\left(\Delta f-\Delta f_c\right),
$$

with $\Delta f_c$ the centre of the band. A phase linear in offset is what a
delay does, so the pulse acts on the band like a delay $t_{\mathrm{eq}}$.
Changing the delay after the pulse from $T$ to $T-t_{\mathrm{eq}}$ removes the
slope (method 2). The constant left at the band centre,
$c\approx\phi_c-360^\circ\,t_{\mathrm{eq}}\,\Delta f_c$, is removed by the
phase of the next pulse or of the receiver (method 3). $T$ is chosen as
$\max(0.12,\,2|t_{\mathrm{eq}}|+0.05)$ ms, so the corrected delay stays
positive.

For the Q3 pulse over the C$\alpha$ band: $t_{\mathrm{eq}}=-15.2$ µs (the
delay after the pulse is lengthened by 15.2 µs) and $c=-97.4^\circ$. The error
over the band is up to 110.5° uncorrected, spreads over 1.6° after the delay
correction, and stays below 1.6° after both.

### 11.7 Implementation contract

- $\phi_{\mathrm{BS}}$ is measured from a simulation against a delay of the
  same length (Section 11.2). The expressions of Section 11.4 are estimates
  and are never used to compute it.
- `OffsetPulse` applies the ramp $e^{\,i2\pi\nu_p(t_k-aT)}$ at step midpoints,
  leaves the amplitude unchanged and acts at $+\nu_p$ for both signs of
  $\bar\gamma$.
- The measured phase and both estimates carry the sign of $D$, independent of
  the sign of $\bar\gamma$.
- Offsets where $M_z$ from $\hat z$ drops below $1-$`excited_tol` are flagged
  and returned as NaN.
- The phase is unwrapped on each side of the first pulse's frequency, from far
  to near.
- Offsets in kHz, times in ms, phases in degrees; chemical shifts are
  converted with `ppm_to_khz` and `nucleus_mhz` (Section 4.6).

### 11.8 Validation requirements

`tests/test_bloch_siegert.py`, with the Q3 pulse of Section 11.4 unless stated:

- `test_units`: $\nu_0(^{13}\mathrm{C})=150.9$ MHz at 600 MHz; 176 ppm lies
  18.11 kHz from 56 ppm.
- `test_offset_pulse_acts_at_its_own_frequency`: a $90^\circ$ pulse at
  +5 kHz excites +5 kHz and leaves −5 kHz untouched, for $^{1}$H and $^{15}$N.
- `test_phase_of_preset_1`: $\phi_{\mathrm{BS}}=-97.4^\circ\pm1^\circ$ at
  56 ppm; the integral within 8° and the approximation within 3° of it; at
  0 ppm the approximation within 3 %.
- `test_excited_offsets_are_masked`: 176 ppm is flagged and NaN, 56 ppm is
  not.
- `test_carrier_does_not_change_the_phase`: with the carrier on C$\alpha$ or
  on C′, $\phi_{\mathrm{BS}}$ over the C$\alpha$ band agrees within 0.5°.
- `test_mirror_case_has_the_opposite_sign`: a pulse 120 ppm below the spins
  gives the opposite phase to one 120 ppm above, equal in size within 5 %.
- `test_method_1_cancels_the_phase`: `one` above 80°, `two` below 0.5°.
- `test_methods_2_and_3_preset_1`: $t_{\mathrm{eq}}=-15.2\pm0.5$ µs,
  $c=-97.4^\circ\pm1^\circ$, the corrected error below 2°, the uncorrected
  above 80°.
- `test_theory_sign_does_not_depend_on_gamma`: for $^{1}$H and $^{15}$N, both
  estimates have the sign of the measured phase below and above the pulse.

The sampling error is small: $\phi_{\mathrm{BS}}$ at 56 ppm changes by less
than 0.06° between 250 and 2000 points.

### 11.9 Known limitations

- The module uses only the Bloch engine, so the phase is that of uncoupled
  spins without relaxation.
- The original Bloch–Siegert shift from the counter-rotating field is not
  modelled (Section 11.1).
- The estimates of Section 11.4 assume adiabatic following; their error grows
  as the spin approaches the pulse.
- The excitation threshold `excited_tol` = 0.01 is a choice. A spin just
  outside it is reported with a phase that may include a small part of the
  excitation.
- `equivalent_delay` assumes the phase is linear over the band. The
  residual (1.6° above) is the curvature of $\phi_{\mathrm{BS}}$, and it grows
  for bands closer to the pulse.
- `mirror_echo` has been checked only with a short hard refocusing pulse that
  is ideal over the band.
- With several pulses at different frequencies, `bs_phase` unwraps from the
  first pulse's frequency only.

## References for Section 11

1. F. Bloch and A. Siegert, “Magnetic resonance for nonrotating fields,”
   *Physical Review* **57**, 522–527 (1940). DOI:
   [10.1103/PhysRev.57.522](https://doi.org/10.1103/PhysRev.57.522).
2. L. Emsley and G. Bodenhausen, “Phase shifts induced by transient
   Bloch–Siegert effects in NMR,” *Chemical Physics Letters* **168**, 297–303
   (1990). DOI:
   [10.1016/0009-2614(90)85614-I](https://doi.org/10.1016/0009-2614(90)85614-I).