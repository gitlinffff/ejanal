# Radius versus SRP-strength map

`orbit_analysis1.py` is a standalone, NumPy/Matplotlib script for the six
characteristic radius curves in `Literatures/nbody_rotating_force.pdf`, sections
1.3-1.5. It overlays every dust particle from the first stored snapshot.
The default horizontal range is epsilon = 1e-6 to 1e3, with logarithmic axes.

From the Didymos workspace root, compare the supplied examples:

```sh
python3 scix-ej/repos/ejanal/orbital_dynamics/orbit_analysis1.py \
  data_high_shortterm_snapshot_data/day_0/001_snapshots.pkl \
  conegen/fabio_cone_exp3/reb_results/run_100000_id19_doublecone/day_0.00_snapshots.pkl \
  --output scix-ej/repos/ejanal/orbital_dynamics/results1/radius_epsilon.png
```

For another file, pass its path as the sole input. Multiple files receive
separate panels, so different solar geometries can have different corotation
scales. Only open trusted pickle files.

## Input conventions

- Access `data['p_t'][0]`. Rows 0-3 are Didymos, Dimorphos, Sun and Earth;
  dust starts at row 4.
- Columns 0-6 are ID, x, y, z, vx, vy, vz. Positions and velocities are already
  in nonrotating Didymos-system-barycentric coordinates, in metres and m/s.
- For seven-column files, `data['radius_dust']` provides a scalar grain
  radius, or an array aligned with dust rows.
- For eight-column files, dust column 7 provides each grain's radius and
  takes precedence over any radius metadata. Body size values do not enter
  the dust SRP calculation.
- Grain sizes are radii in metres, not diameters. The script does not change
  them or propagate particle trajectories.

The constants at the top retain this script's original M=5.5e11 kg,
a=1170 m, and equal-density mass fraction from body radii 425 and 87.5 m.
These are explicit model assumptions; they are not inferred from a pickle
that does not store masses. They intentionally differ from the volume-based
mass split in the separate, older `orbit_analysis.py`.

## Calculations

`calculate_regime(path)` returns the IDs, grain radii, SRP acceleration,
epsilon, distance/a and six dimensionless characteristic radii per particle.
Here r is the actual distance from the DSB origin, not semimajor axis.
F is SRP acceleration at the individual particle's heliocentric distance:
`3*S*Qpr/(4*c*rho*s)*(AU/D_sun)^2`. Solar tidal gravity is not included in
this spatially uniform-force parameter.

`characteristic_radii(epsilon, nu, mu)` returns r_c/a, r_sec/a, r_F/a,
r_kappa/a, r_F/(4a), and r_omega/a. Each formula has an explanatory comment
and reference in the source. `plot_regime(data, output_path)` draws the map;
it also accepts a list of result dictionaries for multiple panels.

The default nu is the instantaneous signed solar-direction azimuthal rate
about the binary normal divided by sqrt(GM/a^3). Use `--nu VALUE` to supply
a particular omega/Omega instead. Radius scales use abs(nu); resonance and
corotation require matching rotation senses. With zero nu, the two infinite
corotation scales are omitted from the finite plot.

These are the reference's circular, coplanar, weak-uniform-force scales,
formally extended across the full requested epsilon range. The prograde
chaotic edge is empirical, r_F is an approximate quasi-static saddle, and
r_F/4 is a circular-energy scale. No claim of long-term stability follows
from an instantaneous point's location on this map.
For this small mass ratio (mu approximately 0.00865), the chaotic-edge formula
extrapolates the original HW99 calibration (mu >= 0.1); see
[Holman & Wiegert 1999](https://arxiv.org/abs/astro-ph/9809315).

Validation from `scix-ej/repos/ejanal`:

```sh
MPLCONFIGDIR=/tmp/didymos-matplotlib /Users/linfel/.pyenv/bin/python3 \
  -m unittest discover -s orbital_dynamics/tests -p test_orbit_analysis1.py -v
```
