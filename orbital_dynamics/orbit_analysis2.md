# Eccentricity versus semimajor-axis phase diagram

`orbit_analysis2.py` implements the boundaries of Fig. 4.1 in
`Literatures/nbody_rotating_force.pdf`, using sections 1.5, 3.3-3.4 and 4.3.
It is self-contained, with its own SI constants, snapshot reader and radius
calculations; it does not import any sibling script.
The first frame is `data['p_t'][0]`; rows 0-3 are Didymos, Dimorphos, Sun,
Earth, then dust. Columns are ID,x,y,z,vx,vy,vz[,grain_radius].
Seven-column inputs use `radius_dust`; eight-column inputs use dust column 7.
Positions and velocities must already be in nonrotating DSB axes. Sizes are
radii in metres. Only open trusted local pickle files.

From the workspace root:

```sh
python3 scix-ej/repos/ejanal/orbital_dynamics/orbit_analysis2.py \
  data_high_shortterm_snapshot_data/day_0/001_snapshots.pkl \
  conegen/fabio_cone_exp3/reb_results/run_100000_id19_doublecone/day_0.00_snapshots.pkl \
  --output scix-ej/repos/ejanal/orbital_dynamics/results2/eccentricity_semimajor_axis.png
```

For another snapshot, replace the input paths. Add `--a-range 0.02 1000` to
zoom the positive a_p/a diagram; excluded bound points are counted on it.
The default positive x-axis upper limit is 10*r_omega/a. Points beyond the
limits remain in the results and are counted on the plot. With nu=0,
r_omega is infinite, so the default uses finite data/scale extents instead.
Explicit `--a-range` values override both limits. No sampling is used.
Each snapshot gets a bound-orbit phase diagram and an unbound companion.

## Orbital elements and plotted lines

Using GM for the binary monopole, the script computes

```text
h = r cross v
e_vector = (v cross h)/GM - r/|r|
e = |e_vector|
E = v^2/2 - GM/|r|
a_p = -GM/(2E) = 1/(2/|r| - v^2/GM)
```

The positions r and velocities v are relative to the DSB; a in a_p/a is the
binary separation, not the particle's instantaneous distance. Positive a_p is
bound and negative a_p is hyperbolic. Values of E indistinguishable from zero
at floating-point precision are treated as parabolic, with infinite a_p.
Those points remain in the returned results and are counted, but cannot be
plotted at a finite semimajor axis. These are osculating two-body elements,
not conserved full-binary/SRP orbital energies.

The bound diagram has linear eccentricity from 0 to 1 and logarithmic a_p/a.
It draws solid lines for q=r_c, Q=r_F, a_p=r_F/4, and e_f(a_p) for a single
size. Here q=a_p(1-e) and Q=a_p(1+e). Dotted vertical markers show
r_c, r_sec, r_F, r_kappa and r_omega, divided by the binary separation.
The r_F/4 threshold is drawn only as the solid energy boundary, with no
redundant dotted marker.

For mixed grain sizes, r_kappa, r_F and r_F/4 are families of scales.
Their min/max limits and faint bands are shown; the apoapsis and escape-energy
solid boundaries likewise show min/max size envelopes. There is no arbitrary
single representative grain size and no single forced-eccentricity curve.
The labels explicitly mark the range boundaries.

## Uniform SRP and forced eccentricity

For these orbit-averaged diagrams the uniform SRP acceleration uses the Sun's
distance from the DSB, rather than the instantaneous heliocentric distance of
each particle. Thus grains of exactly the same radius share one epsilon and
one e_f curve. This deliberately differs from the tiny local-distance SRP
variation in the spatial map of `orbit_analysis1.py`. It does not alter the
snapshot. The external parameter is SRP alone, not full solar gravity.

The code uses the full signed-frequency linear formula, not just the
inner-region power-law approximation:

```text
x = a_p/a
n/Omega = x^(-3/2)
g_Q/Omega = (3/4) mu(1-mu) x^(-7/2)
omega_S/Omega = (3/2) epsilon sqrt(x)
e_f = omega_S / |sense*g_Q - omega|
```

When |omega| is negligible compared with g_Q, e_f approaches (a_p/r_kappa)^4.
An exact frequency match has divergent linear e_f, exposing the breakdown
of small-e theory. The selected `--sense +1` (default) or `--sense -1` applies
to the planar reference curve and returned forced-e comparisons. It is not inferred from
each inclined particle's actual precession. Signed nu is inferred from the
snapshot solar/binary geometry; `--nu VALUE` overrides it. For the examples,
nu is negative relative to the binary's angular momentum, so the prograde
reference curve has no apsidal-corotation divergence. The dotted r_sec is
still the magnitude-matching length scale, as labeled by the figure footnote.

## Saved periapsis groups and HST colors

All particles are now colored by their reference-snapshot periapsis:
red, group 0: q <= r_c; blue, group 1: q > r_c. The equality belongs to
group 0. For bound orbits this is exactly the division a_p(1-e)=r_c.
We compute q=|r cross v|^2/[GM(1+e)], which also remains defined for
hyperbolic and parabolic orbits. This is a geometric osculating-periapsis
diagnostic, not a guarantee of entering the chaotic zone or surviving.

Each invocation automatically saves one compressed NPZ per input snapshot
in `<output parent>/particle_groups/`; override with `--groups-dir DIR`.
Names start with the input's 1-based index, followed by its filename stem.
The archive contains `particle_ids`, `group` (0 or 1), names/colors,
periapsis, r_c, grain radius, eccentricity, a_p/a, source snapshot path and
binary parameters. IDs must be unique integers. These files contain every
dust particle, including points outside the figure limits and parabolic states.
The older own-size forced-e flags are still returned by the calculation.

Use an archive from the **same simulation** for the HST view; particle IDs
can be reused between unrelated runs. The reader matches IDs rather than row
numbers, allowing later snapshots to remove/reorder particles. Missing IDs
raise an error. The saved groups remain reference labels and are not
recomputed from the later snapshot's orbit.

For the two-input command above, plot data B at a later time with:

```sh
python3 scix-ej/repos/ejanal/r_vary/synthesize_snapshot_hst.py \
  conegen/fabio_cone_exp3/reb_results/run_100000_id19_doublecone/day_11.86_snapshots.pkl \
  --particle-groups scix-ej/repos/ejanal/orbital_dynamics/results2/particle_groups/02_day_0.00_snapshots_particle_groups.npz \
  --groups-only \
  --output-dir scix-ej/repos/ejanal/orbital_dynamics/results2/hst_groups_day_11.86
```

This writes `synthetic_snapshot_groups.png` and `particle_groups_hst.npz`,
with current IDs, aligned reference group codes and projected positions in
metres. It is a categorical particle scatter in the usual HST field of view,
not a brightness image. Omit `--groups-only` to also run the existing
brightness synthesis; the group option does not change its brightness weights.
Both 7- and 8-column snapshots are supported. Group-only mode uses the
snapshot geometry without requiring its day to occur in `coordinates.py`.

`calculate_regime(path)` returns all IDs, e-vectors, e, signed a_p,
a_p/a, bound/unbound/parabolic flags, epsilon, characteristic scales and
own-size forced-e comparisons. Unbound points have NaN e_f and neither
above/below flag; bound-orbit secular averaging does not apply to them.
`plot_regime(result, output)` accepts one result or a list of results.

## Interpretation of the supplied examples

Data A contains 115,235 bound and 584,084 hyperbolic particles. All its bound
particles have e0<=their forced e_f in this formal prograde model. Its strong
SRP forcing lies outside the weak-force assumptions; this is not evidence
that those particles are protected.

Both T0 inputs have only group-0 particles: 699,319 in A and 100,000 in B.
Their q>r_c group is empty; this follows from the input states, not plotting
or sampling. The exported archives retain every ID.

Data B contains 100,000 hyperbolic particles and no bound particles under the
specified DSB monopole calculation. Its requested bound-diagram curves are
shown, but its actual points appear in the unbound companion. Assigning them
an e_f from a negative semimajor axis would be physically invalid.

The curves assume a circular, coplanar, weak uniform-force problem. r_F is
an approximate quasi-static saddle and r_F/4 an approximate circular energy
scale. The empirical prograde r_c formula is extrapolated at this small mass
ratio. Neither color nor location proves long-term survival or libration.

Validation from `scix-ej/repos/ejanal`:

```sh
MPLCONFIGDIR=/tmp/didymos-matplotlib /Users/linfel/.pyenv/bin/python3 \
  -m unittest discover -s orbital_dynamics/tests -p test_orbit_analysis2.py -v
```
