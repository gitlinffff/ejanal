"""Eccentricity versus osculating semimajor axis, following PDF Fig. 4.1.

Standalone SI calculations for 7/8-column particle snapshots. Inputs must
already use nonrotating DSB coordinates.
Example: python3 orbit_analysis2.py A.pkl B.pkl --output phase_diagram.png
"""
import argparse
from pathlib import Path
import pickle

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

G = 6.6743e-11                  # m^3 kg^-1 s^-2
M_SYSTEM = 5.5e11               # kg
R_DIDY, R_DIMOR = 425.0, 87.5   # m; retain this script's equal-density model
MU_SYS = G * M_SYSTEM
MU2 = R_DIMOR**3 / (R_DIDY**3 + R_DIMOR**3)
SEP_SYS = 1170.0                # binary separation a [m], not dust semimajor axis
S, Qpr = 1361.0, 1.0            # solar flux at 1 AU [W/m^2], pressure efficiency
AU, c = 1.496e11, 299792458.0    # m, m/s
rho_dust = 3000.0               # kg/m^3
GROUP_NAMES = np.array(['periapsis_inside_or_on_rc', 'periapsis_outside_rc'])
GROUP_COLORS = np.array(['#c83e4d', '#3478bd'])


def load_particle_data(filepath):
    """Load a trusted local pickle; missing files raise FileNotFoundError."""
    with open(filepath, 'rb') as stream:
        return pickle.load(stream)


def read_snapshot(filepath):
    """Read a 7/8-column snapshot: return the frame and dust radii in metres."""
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


def orbital_elements(r, v):
    """DSB monopole osculating elements; bound a>0, hyperbolic a<0.

    These are instantaneous two-body diagnostics, not invariants of the full
    binary + SRP problem. Parabolic states have a=infinity and no finite plot
    coordinate; they are retained in the result and counted on the figure.
    """
    distance = np.linalg.norm(r, axis=1)
    if np.any(distance == 0):
        raise ValueError('osculating elements are undefined at the DSB origin')
    h = np.cross(r, v)
    e_vec = np.cross(v, h)/MU_SYS - r/distance[:, None]
    e = np.linalg.norm(e_vec, axis=1)
    energy = np.sum(v*v, axis=1)/2 - MU_SYS/distance
    # Same vis-viva formula as 1/(2/r-v^2/GM), with a tolerance for roundoff
    # at escape so near-zero cancellation cannot generate spurious huge a.
    parabolic = abs(energy) <= 8*np.finfo(float).eps*MU_SYS/distance
    a_p = np.full(len(r), np.inf)
    np.divide(-MU_SYS, 2*energy, out=a_p, where=~parabolic)
    # q=a_p(1-e) away from parabolic escape. This equivalent expression
    # avoids infinity*zero and works for bound, hyperbolic and radial states.
    periapsis = np.sum(h*h, axis=1)/(MU_SYS*(1+e))
    return {'e': e, 'e_vec': e_vec, 'a_p_m': a_p, 'a_p_over_a': a_p/SEP_SYS,
            'periapsis_m': periapsis,
            'bound': (energy < 0) & ~parabolic,
            'unbound': (energy > 0) & ~parabolic, 'parabolic': parabolic}


def forced_eccentricity(x, epsilon, nu, sense=1):
    """Linear forced eccentricity at x=a_p/a (PDF Eqs. 1.6, 3.6).

    g_Q/Omega=(3/4)mu(1-mu)x^(-7/2), omega_S/Omega=(3/2)epsilon*sqrt(x).
    Hence e_f=omega_S/|sense*g_Q-omega|. When |omega| << g_Q this reduces
    to (a_p/r_kappa)^4. Keep the full denominator and signed nu, since the
    supplied solar orbit counterrotates relative to the binary.
    This selected planar sense is shared by the reference curves and colors;
    it is not a fit to each inclined particle's actual precession frequency.
    """
    x, eps = np.broadcast_arrays(np.asarray(x, float), np.asarray(epsilon, float))
    if np.any(~np.isfinite(x)) or np.any(x <= 0) or np.any(~np.isfinite(eps)) or np.any(eps <= 0):
        raise ValueError('forced-eccentricity x and epsilon must be finite and positive')
    if not np.isfinite(nu) or sense not in (-1, 1):
        raise ValueError('nu must be finite and sense must be +1 or -1')
    gq = 0.75*MU2*(1-MU2)*x**(-3.5)
    ws = 1.5*eps*np.sqrt(x)
    detuning = abs(sense*gq - nu)
    return np.divide(ws, detuning, out=np.full(x.shape, np.inf), where=detuning > 0)


def calculate_regime(filepath, nu=None, sense=1):
    """Return particle elements, SRP scales and own-size e_f comparisons.

    Use the solar distance at the DSB for a uniform force at each grain size.
    Thus equal-size particles share exactly one e_f curve; mixed sizes get
    distinct curves without tiny artificial differences from local distance.
    Left/right is represented by e>e_f(x) / e<=e_f(x), respectively, on an
    increasing branch. Near resonance the curve need not be monotonic, so
    the inequality is the precise diagnostic, not a global geometric side.
    """
    p, radius = read_snapshot(filepath)
    solar_distance = np.linalg.norm(p[2, 1:4])
    if solar_distance == 0:
        raise ValueError('the Sun cannot coincide with the DSB')
    epsilon = (3*S*Qpr/(4*c*rho_dust*radius)
               * (AU/solar_distance)**2 * SEP_SYS**2/MU_SYS)
    nu_signed = forcing_frequency_ratio(p) if nu is None else float(nu)
    radii = characteristic_radii(epsilon, nu_signed)
    elements = orbital_elements(p[4:, 1:4], p[4:, 4:7])
    # Evaluate each bound particle against the curve for ITS grain radius.
    # e_f from bound-orbit secular averaging is undefined for hyperbolas.
    ef = np.full(len(radius), np.nan)
    bound = elements['bound']
    ef[bound] = forced_eccentricity(elements['a_p_over_a'][bound], epsilon[bound], nu_signed, sense)
    return {'ids': p[4:, 0].copy(), 'radius_dust_m': radius, 'epsilon': epsilon,
            'nu_signed': nu_signed, 'sense': sense, 'label': Path(filepath).stem,
            'e_forced': ef, 'above_e_f': bound & (elements['e'] > ef),
            'below_e_f': bound & (elements['e'] <= ef),
            # Group 0 includes the boundary; group 1 strictly clears it.
            # This is a periapsis diagnostic, not a proof of dynamical chaos.
            'periapsis_group': (elements['periapsis_m'] > radii['r_c']*SEP_SYS).astype(np.uint8),
            **elements, **radii}


def save_particle_groups(data, output_path, source_snapshot):
    """Export every reference-snapshot ID and its q/r_c group, not row order.

    The HST script can join these labels to a later subset/reordering by ID.
    Use one file per simulation: IDs can be reused in unrelated runs.
    """
    ids = np.asarray(data['ids'])
    if (not np.isfinite(ids).all() or np.any(ids != np.floor(ids))
            or np.any(abs(ids) >= 2**63) or len(np.unique(ids)) != len(ids)):
        raise ValueError('group export requires unique finite int64 particle IDs')
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, schema_version=np.array(1), particle_ids=ids.astype(np.int64),
                        group=data['periapsis_group'], group_names=GROUP_NAMES, group_colors=GROUP_COLORS,
                        periapsis_m=data['periapsis_m'], r_c_m=data['r_c']*SEP_SYS,
                        radius_dust_m=data['radius_dust_m'], eccentricity=data['e'],
                        a_p_over_a=data['a_p_over_a'],
                        source_snapshot=np.array(str(Path(source_snapshot).resolve())),
                        mass_system_kg=np.array(M_SYSTEM), binary_separation_m=np.array(SEP_SYS),
                        mass_fraction_secondary=np.array(MU2))


def draw_boundaries(ax, data, x):
    """Solid Fig. 4.1 boundaries and dotted vertical length-scale markers.

    For multiple sizes there is no unique r_F, r_kappa or r_F/4. Draw their
    min/max envelopes with light shading, not an arbitrary representative
    size. r_c, r_sec and r_omega are independent of grain size.
    """
    rc = data['r_c'][0]
    eps_min = data['epsilon'].min()
    rf_min, rf_max = data['r_F'].min(), data['r_F'].max()
    one_size = np.all(data['radius_dust_m'] == data['radius_dust_m'][0])
    # q=a_p(1-e)=r_c -> e=1-(r_c/a)/x. Above it, q<r_c.
    ax.plot(x, 1-rc/x, color='#c83e4d', lw=1.7, label=r'$a_p(1-e)=r_c$')
    ax.fill_between(x, np.maximum(0, 1-rc/x), 1, color='#c83e4d', alpha=0.05)
    # Q=a_p(1+e)=r_F -> e=(r_F/a)/x-1. Mixed sizes give a family.
    ax.plot(x, rf_min/x-1, color='#8553a1', lw=1.5,
            label=r'$a_p(1+e)=r_F$' + ('' if one_size else ' (size envelope)'))
    if not one_size:
        ax.plot(x, rf_max/x-1, color='#8553a1', lw=1.5)
        ax.fill_between(x, rf_min/x-1, rf_max/x-1, color='#8553a1', alpha=0.06)
    # Circular, quasi-static energy threshold a_p=r_F/4: solid vertical line.
    for i, value in enumerate(np.unique([rf_min/4, rf_max/4])):
        ax.axvline(value, color='#b77925', lw=2.5,
                   label=r'$a_p=r_F/4$' + ('' if one_size else ' (range)') if i == 0 else None)
    if not one_size:
        ax.axvspan(rf_min/4, rf_max/4, color='#b77925', alpha=0.035)
    # One forced-e curve for one grain size; mixed sizes have no unique curve.
    # Point colors instead show the periapsis groups on both panels.
    if one_size:
        ef = forced_eccentricity(x, eps_min, data['nu_signed'], data['sense'])
        ax.plot(x, ef, color='#2478ba', lw=1.8, label=r'$e_f(a_p)$')
    for key, label, color in (
        ('r_c', r'$r_c$', '#c83e4d'), ('r_sec', r'$r_{sec}$*', '#3478bd'),
        ('r_F', r'$r_F$', '#8553a1'), ('r_kappa', r'$r_\kappa$', '#159b8e'),
        ('r_omega', r'$r_\omega$*', '#555555'),
    ):
        values = data[key][np.isfinite(data[key])]
        if len(values) == 0:
            continue
        lower, upper = values.min(), values.max()
        for i, value in enumerate(np.unique([lower, upper])):
            ax.axvline(value, color=color, ls=':', lw=1.2,
                       label=label + (' (range)' if lower != upper else '') if i == 0 else None)
        if lower != upper:
            ax.axvspan(lower, upper, color=color, alpha=0.035)


def plot_regime(datasets, output_path, a_range=None):
    """Fig. 4.1 bound-orbit diagram plus an unbound companion per snapshot.

    No sampling. The default upper limit is 10*r_omega/a; --a-range can
    override the bound diagram limits, with excluded points counted. For
    zero forcing-rotation frequency r_omega is infinite, so use finite data
    and scale extents instead.
    """
    if isinstance(datasets, dict):
        datasets = [datasets]
    if not datasets:
        raise ValueError('provide at least one calculated snapshot')
    if a_range is not None and (len(a_range) != 2 or not np.isfinite(a_range).all()
                               or not 0 < a_range[0] < a_range[1]):
        raise ValueError('a_range must contain two increasing finite positive values')
    fig, axes = plt.subplots(len(datasets), 2, figsize=(15, 6.5*len(datasets)),
                             squeeze=False, layout='constrained')
    for (ax, unbound_ax), data in zip(axes, datasets):
        bound, unbound = data['bound'], data['unbound']
        all_scales = np.concatenate([data[key][np.isfinite(data[key])] for key in
                                     ('r_c', 'r_sec', 'r_F', 'r_kappa', 'r_F/4', 'r_omega')])
        bound_x = data['a_p_over_a'][bound]
        if a_range is None:
            candidates = np.concatenate([all_scales, bound_x])
            lo = candidates.min()*0.7
            r_omega = data['r_omega'][0]  # already normalized by binary separation
            hi = 10*r_omega if np.isfinite(r_omega) else candidates.max()*1.4
        else:
            lo, hi = a_range
        x = np.geomspace(lo, hi, 2500)
        draw_boundaries(ax, data, x)
        for group, color, label in ((0, GROUP_COLORS[0], r'$q\leq r_c$'),
                                     (1, GROUP_COLORS[1], r'$q>r_c$')):
            mask = bound & (data['periapsis_group'] == group)
            ax.scatter(data['a_p_over_a'][mask], data['e'][mask], s=3, color=color,
                       alpha=0.25, rasterized=True, zorder=4, label=f'{label}: {mask.sum():,}')
        outside = np.count_nonzero(bound & ((data['a_p_over_a'] < lo) | (data['a_p_over_a'] > hi)))
        title = (f"{data['label']}: {bound.sum():,} bound particles\n"
                 f"Forced-curve sense={data['sense']:+d}, signed nu={data['nu_signed']:.4g}")
        ax.set(xscale='log', xlim=(lo, hi), ylim=(0, 1), xlabel=r'$a_p/a$',
               ylabel=r'Initial eccentricity $e_0$', title=title)
        ax.text(0.02, 0.02, f'{outside:,} bound points outside x limits', transform=ax.transAxes, fontsize=8)
        ax.legend(fontsize=7, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.12))
        # Negative semimajor axes cannot go on the positive logarithmic bound
        # diagram. Keep every hyperbolic point in this signed-axis companion.
        # Use the same periapsis groups for hyperbolas; q is still defined.
        unbound_ax.scatter(data['a_p_over_a'][unbound], data['e'][unbound], s=3,
                           c=GROUP_COLORS[data['periapsis_group'][unbound]], alpha=0.25, rasterized=True)
        unbound_ax.axhline(1, color='#555555', lw=1, ls=':')
        unbound_ax.set(xlabel=r'Signed $a_p/a$ (negative = hyperbolic)',
                       ylabel=r'Initial eccentricity $e_0$', title=f"{unbound.sum():,} unbound particles (no bound-orbit $e_f$)")
        if unbound.any():
            ux, ue = data['a_p_over_a'][unbound], data['e'][unbound]
            if abs(ux).max()/abs(ux).min() > 100:
                unbound_ax.set_xscale('symlog', linthresh=abs(ux).min()/10)
            if ue.max()/ue.min() > 100:
                unbound_ax.set_yscale('log')
            # Explicit limits avoid transformed-axis autoscaling adding huge
            # positive-a or negative-e empty regions to an unbound diagram.
            unbound_ax.set_xlim(ux.min()*1.1, ux.max()*0.9)
            unbound_ax.set_ylim(min(1.0, ue.min())*0.98, ue.max()*1.05)
        unbound_ax.text(0.02, 0.02, f"{data['parabolic'].sum():,} parabolic states: infinite a, not plotted",
                        transform=unbound_ax.transAxes, fontsize=8)
        for axis in (ax, unbound_ax):
            axis.grid(which='major', alpha=0.18)
    fig.supxlabel('Colors: reference osculating periapsis q <= r_c (red), q > r_c (blue); size-dependent boundaries are ranges.\n'
                  '*Corotation scales require matching rotation sense. Linear secular curves are approximate, not stability predictions.', fontsize=9)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshots', nargs='+', type=Path, help='Trusted 7/8-column snapshot pickle(s)')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent/'results2'/'eccentricity_semimajor_axis.png')
    parser.add_argument('--nu', type=float, help='Override signed omega/Omega')
    parser.add_argument('--sense', type=int, choices=(-1, 1), default=1,
                        help='Planar orbital sense for forced curves: +1 prograde, -1 retrograde')
    parser.add_argument('--a-range', nargs=2, type=float, metavar=('MIN', 'MAX'), help='Optional positive a_p/a zoom')
    parser.add_argument('--groups-dir', type=Path, help='Group archives directory (default: <output parent>/particle_groups)')
    args = parser.parse_args(argv)
    datasets = [calculate_regime(path, args.nu, args.sense) for path in args.snapshots]
    plot_regime(datasets, args.output, args.a_range)
    groups_dir = args.groups_dir or args.output.parent/'particle_groups'
    for index, (path, data) in enumerate(zip(args.snapshots, datasets), start=1):
        group_path = groups_dir/f'{index:02d}_{path.stem}_particle_groups.npz'
        save_particle_groups(data, group_path, path)
        print(f"{data['label']}: {data['bound'].sum():,} bound, {data['unbound'].sum():,} unbound, "
              f"{data['parabolic'].sum():,} parabolic; e>own e_f: {data['above_e_f'].sum():,}, "
              f"e<=own e_f: {data['below_e_f'].sum():,}; signed nu={data['nu_signed']:.6g}, sense={data['sense']:+d}")
        print(f"Groups: q<=r_c: {np.count_nonzero(data['periapsis_group'] == 0):,}, "
              f"q>r_c: {np.count_nonzero(data['periapsis_group'] == 1):,}; saved {group_path.resolve()}")
    print(f'Saved {args.output.resolve()}')


if __name__ == '__main__':
    main()
