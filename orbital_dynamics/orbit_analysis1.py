"""Plot the rotating-force radius map and a supplied particle snapshot (SI units).

Reference: Literatures/nbody_rotating_force.pdf, sections 1.3-1.5.
Rows are Didymos, Dimorphos, Sun, Earth, then dust, in nonrotating DSB axes.
Columns are ID,x,y,z,vx,vy,vz[,grain_radius]. Sizes are radii in metres.

Examples (from the workspace root):
    python3 scix-ej/repos/ejanal/orbital_dynamics/orbit_analysis1.py SNAPSHOT.pkl
    python3 scix-ej/repos/ejanal/orbital_dynamics/orbit_analysis1.py A.pkl B.pkl --output comparison.png
"""
import argparse
from pathlib import Path
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

G = 6.6743e-11                  # m^3 kg^-1 s^-2
M_SYSTEM = 5.5e11               # kg
R_DIDY, R_DIMOR = 425.0, 87.5   # m; retain this script's equal-density model
MU_SYS = G * M_SYSTEM
MU2 = R_DIMOR**3 / (R_DIDY**3 + R_DIMOR**3)
SEP_SYS = 1170.0                # binary separation a [m], not dust semimajor axis
S, Qpr = 1361.0, 1.0            # solar flux at 1 AU [W/m^2], pressure efficiency
AU, c = 1.496e11, 299792458.0    # m, m/s
rho_dust = 3000.0               # kg/m^3
EPSILON_RANGE = (1e-6, 1e3)


def load_particle_data(filepath):
    """Load a trusted local pickle; missing files raise FileNotFoundError."""
    with open(filepath, 'rb') as stream:
        return pickle.load(stream)


def forcing_frequency_ratio(particles):
    """Instantaneous signed nu=omega/Omega from solar and binary geometry.

    SRP points opposite the Sun, with the same angular rate. Its azimuthal
    rate about the binary normal is (R_sun x V_sun).z / |R_sun,plane|^2.
    This is a local approximation to the PDF's constant, coplanar omega.
    DSB coordinates already have the barycentre's position/velocity removed.
    """
    binary_r = particles[1, 1:4] - particles[0, 1:4]
    binary_v = particles[1, 4:7] - particles[0, 4:7]
    normal = np.cross(binary_r, binary_v)
    norm = np.linalg.norm(normal)
    if norm == 0:
        raise ValueError('binary angular momentum is zero; supply --nu explicitly')
    normal /= norm
    sun_r, sun_v = particles[2, 1:4], particles[2, 4:7]
    sun_plane = sun_r - np.dot(sun_r, normal)*normal
    projected_r2 = np.dot(sun_plane, sun_plane)
    if projected_r2 == 0:
        raise ValueError('solar azimuth is undefined; supply --nu explicitly')
    omega = np.dot(np.cross(sun_r, sun_v), normal) / projected_r2
    Omega = np.sqrt(MU_SYS / SEP_SYS**3)  # circular binary mean motion
    return omega / Omega


def characteristic_radii(epsilon, nu, mu=MU2):
    """Return the six requested DIMENSIONLESS lengths r/a.

    The circular, coplanar model assumes weak forcing and |nu| << 1.
    We plot its formal scales across the requested full epsilon range;
    the curves alone do not classify stability or establish libration.
    """
    eps = np.asarray(epsilon, dtype=float)
    if np.any(~np.isfinite(eps)) or np.any(eps <= 0):
        raise ValueError('epsilon must be finite and positive')
    if not np.isfinite(nu) or not 0 < mu <= 0.5:
        raise ValueError('nu must be finite and mu must be in (0, 0.5]')
    # Use magnitudes for length scales; retain nu's sign to identify which
    # orbital sense can corotate. For nu=0, no finite corotation radii exist.
    freq = abs(nu)
    r_sec = (3*mu*(1-mu)/(4*freq))**(2/7) if freq > 0 else np.inf
    r_omega = freq**(-2/3) if freq > 0 else np.inf
    r_F = eps**(-0.5)
    return {
        # Eq. 1.7: empirical circular PROGRADE circumbinary chaotic edge.
        'r_c': np.full(eps.shape, 1.60 + 4.12*mu - 5.09*mu**2),
        # Section 1.5.3: |quadrupole apsidal precession| = |omega|.
        # A resonance requires matching signs, not just matching magnitudes.
        'r_sec': np.full(eps.shape, r_sec),
        # Eq. 1.9: GM/r^2 = F; approximate saddle in quasi-static forcing.
        'r_F': r_F,
        # Eq. 1.8: (3/4)n mu(1-mu)(a/r)^2 = (3/2)F/(n r).
        'r_kappa': (mu*(1-mu)/(2*eps))**0.25,
        # Eq. 1.10: circular orbit energy -GM/(2r) = saddle -2GM/r_F.
        'r_F/4': r_F / 4,
        # Eq. 1.11: n(r)=|omega|; inner/outer forcing-rotation timescale.
        'r_omega': np.full(eps.shape, r_omega),
    }


def read_snapshot(filepath):
    """Shared 7/8-column reader: return the frame and dust radii in metres."""
    data = load_particle_data(filepath)
    p = np.asarray(data['p_t'][0], dtype=float)
    if p.ndim != 2 or p.shape[1] not in (7, 8) or len(p) < 5:
        raise ValueError('snapshot must have N>=5 rows and 7 or 8 columns')
    if not np.isfinite(p[:, :7]).all():
        raise ValueError('snapshot IDs, positions and velocities must be finite')
    dust = p[4:]
    if p.shape[1] == 8:
        radius = dust[:, 7].copy()  # data B: individual grain radii [m]
    else:
        if 'radius_dust' not in data:
            raise ValueError('7-column snapshots require radius_dust metadata')
        try:
            radius = np.broadcast_to(np.asarray(data['radius_dust'], float), (len(dust),)).copy()
        except ValueError as error:
            raise ValueError('radius_dust must be scalar or have one value per dust row') from error
    if np.any(~np.isfinite(radius)) or np.any(radius <= 0):
        raise ValueError('grain radii must be finite and positive')
    return p, radius


def calculate_regime(filepath, nu=None):
    """Calculate snapshot coordinates (epsilon, distance/a) and radius scales.

    Seven-column data use data['radius_dust'] (scalar or dust-aligned array).
    Eight-column data use dust[:,7], even if radius_dust metadata also exists.
    No orbital propagation, grain-size sweep or trajectory classification is
    needed for this instantaneous radius map; every input dust row is kept.
    """
    p, radius = read_snapshot(filepath)
    dust = p[4:]
    # Input positions are already relative to the DSB; r is |position|,
    # not distance to Dimorphos or an osculating semimajor axis.
    distance_dsb = np.linalg.norm(dust[:, 1:4], axis=1)
    distance_sun = np.linalg.norm(dust[:, 1:4] - p[2, 1:4], axis=1)
    if np.any(distance_dsb == 0) or np.any(distance_sun == 0):
        raise ValueError('log-map particles must be away from the DSB and Sun')
    # Spherical grain: cross-section/mass = 3/(4*rho*s).
    # F=a_SRP at EACH grain: 3*S*Qpr/(4*c*rho*s)*(AU/D_sun)^2 [m/s^2].
    # Uniform solar gravity cancels in DSB-relative motion. Its residual tide
    # is position-dependent and is not part of this uniform-force F.
    a_srp = 3*S*Qpr / (4*c*rho_dust*radius) * (AU/distance_sun)**2
    epsilon = a_srp * SEP_SYS**2 / MU_SYS
    nu_signed = forcing_frequency_ratio(p) if nu is None else float(nu)
    radii = characteristic_radii(epsilon, nu_signed)
    return {'ids': dust[:, 0].copy(), 'radius_dust_m': radius,
            'distance_dsb_m': distance_dsb, 'r_over_a': distance_dsb/SEP_SYS,
            'a_srp_m_s2': a_srp, 'epsilon': epsilon, 'nu_signed': nu_signed,
            'label': Path(filepath).stem, **radii}


def plot_regime(datasets, output_path, epsilon_range=EPSILON_RANGE):
    """Plot all particle points; multiple snapshots get separate panels.

    Separate panels allow different solar geometries/nu without incorrectly
    assigning one snapshot's corotation scales to another. No sampling.
    """
    if isinstance(datasets, dict):
        datasets = [datasets]
    lo, hi = epsilon_range
    if not datasets or not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi):
        raise ValueError('provide data and an increasing positive finite epsilon range')
    epsilon = np.geomspace(lo, hi, 1000)
    fig, axes = plt.subplots(1, len(datasets), figsize=(8*len(datasets), 6.5),
                             squeeze=False, layout='constrained')
    for ax, data in zip(axes.flat, datasets):
        curves = characteristic_radii(epsilon, data['nu_signed'])
        for key, label, color, style in (
            ('r_c', r'$r_c$: chaotic edge', '#c83e4d', '-'),
            ('r_sec', r'$r_{sec}$: apsidal corotation*', '#3478bd', '--'),
            ('r_F', r'$r_F$: force dominance', '#8553a1', '-'),
            ('r_kappa', r'$r_\kappa$: precession = Stark pumping', '#159b8e', '-'),
            ('r_F/4', r'$r_F/4$: circular escape scale', '#b77925', '--'),
            ('r_omega', r'$r_\omega$: orbital corotation*', '#444444', ':'),
        ):
            if np.isfinite(curves[key]).any():
                ax.plot(epsilon, curves[key], label=label, color=color, ls=style, lw=1.7)
        ax.scatter(data['epsilon'], data['r_over_a'], s=3, c='#222222', alpha=0.25,
                   rasterized=True, zorder=4, label=f"Snapshot dust ({len(data['ids']):,})")
        title = data['label'] + '\n' + rf"$\mu$={MU2:.5g}, signed $\nu$={data['nu_signed']:.5g}"
        ax.set(xscale='log', yscale='log', xlim=(lo, hi),
               xlabel=r'$\epsilon = F a^2/(GM)$, $F=a_{SRP}$', ylabel=r'$r/a$ (distance to DSB / binary separation)',
               title=title)
        ax.grid(which='major', alpha=0.2)
        ax.legend(loc='upper right', fontsize=8)
        outside = np.count_nonzero((data['epsilon'] < lo) | (data['epsilon'] > hi))
        ax.text(0.02, 0.02, f'{outside:,} particle points outside epsilon limits',
                transform=ax.transAxes, fontsize=8, color='#555555')
    fig.supxlabel('*Corotation requires matching rotation sense; curves are approximate uniform-force scales.', fontsize=9)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', nargs='+', type=Path, help='Trusted particle snapshot pickle(s)')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results1'/'radius_epsilon.png')
    parser.add_argument('--nu', type=float, help='Override signed omega/Omega; otherwise derive from each snapshot')
    args = parser.parse_args(argv)
    datasets = [calculate_regime(path, nu=args.nu) for path in args.snapshots]
    plot_regime(datasets, args.output)
    for data in datasets:
        print(f"{data['label']}: {len(data['ids']):,} particles; "
              f"grain radii {data['radius_dust_m'].min():.6g}-{data['radius_dust_m'].max():.6g} m; "
              f"epsilon {data['epsilon'].min():.6g}-{data['epsilon'].max():.6g}; "
              f"signed nu={data['nu_signed']:.6g}")
    print(f'Saved {args.output.resolve()}')


if __name__ == '__main__':
    main()
