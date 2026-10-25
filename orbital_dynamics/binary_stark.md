# Test particle in a binary plus a constant +x force

`binary_stark.py` directly integrates a planar massless particle in the gravity
of two prescribed circular-orbit point masses, with an additional conservative
acceleration `(F, 0)` acting only on the test particle. It does not average the
binary or soften close encounters. Dependencies are NumPy, SciPy and Matplotlib.

Run from the Didymos workspace root:

```sh
python3 scix-ej/repos/ejanal/orbital_dynamics/binary_stark.py
```

The editable parameters are at the beginning of the script, in `Parameters`,
`PARAMETERS`, and `CASES`. The default values are G=1, system mass=1,
binary separation=1, mu2=0.0086513 and F=1e-6. Thus Omega=1,
T_binary=2*pi and epsilon=F. The binary masses are 1-mu2 and mu2.
The defaults resolve very slow secular evolution over many binary periods;
a complete run can take several minutes. For a quick execution check:

```sh
python3 scix-ej/repos/ejanal/orbital_dynamics/binary_stark.py --periods 5
```

Use `--case breathing`, `--case protected scattering`, or `--output-dir PATH`
to select runs or another destination. A short check tests execution but cannot
show the slow Stark cycles. Launch radius and duration are independently
editable per case in `CASES`.

## Physical equations and initial conditions

The binary barycentre is fixed. With theta=Omega*t+binary_phase,

```text
r1 = -mu2*a*(cos(theta), sin(theta))
r2 = (1-mu2)*a*(cos(theta), sin(theta))
r_ddot = -G*m1*(r-r1)/|r-r1|^3 -G*m2*(r-r2)/|r-r2|^3 + (F,0)
```

Each launch starts at `(r0,0)` with velocity `(0,sqrt(GM/r0))`: a prograde
osculating circular orbit about the DSB monopole. The actual binary potential
is not axisymmetric, so this is not an exact circular solution of the full
forced problem. The force direction remains +x in inertial DSB coordinates;
it does not rotate with the binary. No force is applied to the prescribed
primaries, consistent with a differential acceleration such as grain SRP.

The force potential is `Phi_ext=-F*x`. It is conservative and time-independent.
The **particle's total instantaneous energy is nevertheless not constant**,
because the binary potential changes with time. The code integrates
`W=integral(partial Phi_binary/partial t)dt` as a fifth state and checks
`H(t)-H(0)-W(t)`, where H includes both point-mass potentials and `-F*x`.
This work-balance residual tests the integration without incorrectly imposing
energy conservation. When F=0 the usual CR3BP Jacobi constant is conserved;
the automated tests check this independently.

## Characteristic radii and parameter selection

From `Literatures/nbody_rotating_force.pdf`, sections 1.4-1.5 and 3.3-3.6:

```text
epsilon = F*a^2/(GM)
r_kappa = a*[mu2*(1-mu2)/(2*epsilon)]^(1/4)
r_c = a*(1.60 + 4.12*mu2 - 5.09*mu2^2)
g_Q = (3/4)*sqrt(GM/r0^3)*mu2*(1-mu2)*(a/r0)^2
omega_S = (3/2)*F/sqrt(GM/r0)
```

The default r_kappa is 8.092253 a and the nominal r_c is 1.635262 a.
The force is fixed, so omega_force=0. The small-e forced eccentricity is
`e_f=omega_S/g_Q=(r0/r_kappa)^4`; a circular start reaches approximately
`2*e_f` only when the linear small-e model applies.

| Case | r0/r_kappa | r0/a | Duration / T_binary | Intended behavior |
|---|---:|---:|---:|---|
| protected | 0.50 | 4.046127 | 50,000 | Small eccentricity cycles; precession suppresses pumping |
| breathing | 1.01 | 8.173176 | 160,000 | Large but bounded eccentricity cycles outside r_kappa |
| scattering | 1.40 | 11.329154 | 80,000 maximum | Pumped periapsis enters the binary region; encounter-driven scattering |

The radius r_kappa is a competition-of-rates scale, not a sharp survival
boundary. Even outside it, high-e precession strengthens as `(1-e^2)^(-2)`
and can turn the eccentricity growth around before the orbit reaches the
chaotic zone. This makes a bounded breathing example possible. Further out,
the periapsis can reach the binary and the averaged secular picture fails.

The force was selected by direct parameter exploration. At F=2e-6,
r_kappa=6.804747 a, an initial r0=1.01*r_kappa eventually entered the binary
region instead of remaining a bounded breather. At F=1e-6 the same radius
ratio completed two large cycles in the preliminary million-time-unit run,
with minimum actual radius about 2.20 a. A still weaker F=5e-7 and ratio 1.03
also gave bounded cycles, but needed a longer integration. The default
examples are rerun at tighter tolerances with the work-balance monitor.
`parameter_exploration.csv` records the preliminary trials separately from
the final default-run summary.

## Results and interpretation

The completed default runs gave:

| Case | Maximum e | Minimum actual r/a | Entered nominal chaotic zone? | End |
|---|---:|---:|---|---|
| protected | 0.11038 | 3.60127 | No | Completed 50,000 binary periods |
| breathing | 0.81113 | 2.19375 | No | Completed 160,000 binary periods, two large cycles |
| scattering | 1.10559 | 1.22576 | Yes | Outward 200a passage at about 37,156 binary periods |

The relative work-balance residuals were respectively 3.72e-8, 3.98e-7 and
3.08e-7. The scattering run passed within 0.27106a of the secondary and its
two-body energy changed sign. The trajectory and eccentricity record show
irregular changes after the inward plunge, in contrast with the bounded
cycles of the other cases. Exact later scattering paths can be sensitive to
small parameter or numerical changes; the quoted outcomes describe these
finite runs.

Outputs go to `orbital_dynamics/binary_stark_results/`:

- `trajectories.png`: full trajectories and binary-region zooms. Primaries
  are marked at t=0; they move during the integration. The dashed circles
  show r_c and r_kappa. Start/end points and the +x force are marked.
- `eccentricity.png`: e(t) and actual radius/periapsis histories, using binary
  periods as the time coordinate. Hyperbolic osculating states have e>1.
- `protected.npz`, `breathing.npz`, `scattering.npz`: solver times, five-state
  histories, e, semimajor axis, periapsis, radius, two-body energy and the
  work-balance residual. Solver internal steps preserve close encounters.
- `summary.json`: input parameters, stopping reason, eccentricity/radius
  extrema, closest approaches, chaotic-edge flags and work-balance error.

`integrate_trajectory(radius, periods, parameters)` can launch another orbit.
The separate `plot_trajectory(results, path)` and
`plot_eccentricity(results, path)` functions visualize returned results.
Each result includes its parameter dictionary, so plots retain the correct
normalization when parameters differ between runs.

The 200a outer stopping radius and 1e-4a distance-to-primary cutoffs are
numerical safeguards, not physical escape or collision surfaces. The former
records an outward passage; e>1 alone also does not prove permanent escape
from a constantly forced system. Crossing r_c alone is not a Lyapunov
measurement. Close-encounter distances, changing orbital energy and the
resolved trajectory supply additional evidence for scattering. The empirical
r_c formula is extrapolated at this small mass ratio. Bounded behavior is
established only over the integrated interval, not for all future time.

Validation from `scix-ej/repos/ejanal`:

```sh
MPLCONFIGDIR=/tmp/didymos-matplotlib /Users/linfel/.pyenv/bin/python3 \
  -m unittest discover -s orbital_dynamics/tests -p test_binary_stark.py -v
```
