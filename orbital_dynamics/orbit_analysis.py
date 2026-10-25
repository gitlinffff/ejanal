"""Initial orbital regimes from nbody_rotating_force.pdf (all quantities SI).

Sections 1.3-1.5, 2.2-2.3, 3.4, 4.3-4.5 supply the approximate boundaries.
Single-snapshot candidates do not establish chaos, survival or libration.
Run with --help; see README.md for assumptions and output column definitions.
"""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

G = 6.6743e-11
M_SYSTEM = 5.5e11
# Equal-density volume split in rebound/dart_impact/ej_lowv_cone/problem.c.
VOL_DIDY, VOL_DIMOR = 0.2295409644951028, 0.001830603200702610
M_DIMOR = M_SYSTEM * VOL_DIMOR / (VOL_DIDY + VOL_DIMOR)
M_DIDY = M_SYSTEM - M_DIMOR
MU_SYS, MU2, SEP_SYS = G*M_SYSTEM, M_DIMOR/M_SYSTEM, 1170.0
S, Qpr, AU, c = 1361.0, 1.0, 1.495978707e11, 299792458.0
rho_dust, M_SUN = 3000.0, 1.9884e30
# User-specified grain RADII in metres (rounded values of 50 log-spaced sizes).
DEFAULT_RADII_M = np.array([
    1.00000000e-06, 1.26485522e-06, 1.59985872e-06, 2.02358965e-06,
    2.55954792e-06, 3.23745754e-06, 4.09491506e-06, 5.17947468e-06,
    6.55128557e-06, 8.28642773e-06, 1.04811313e-05, 1.32571137e-05,
    1.67683294e-05, 2.12095089e-05, 2.68269580e-05, 3.39322177e-05,
    4.29193426e-05, 5.42867544e-05, 6.86648845e-05, 8.68511374e-05,
    1.09854114e-04, 1.38949549e-04, 1.75751062e-04, 2.22299648e-04,
    2.81176870e-04, 3.55648031e-04, 4.49843267e-04, 5.68986603e-04,
    7.19685673e-04, 9.10298178e-04, 1.15139540e-03, 1.45634848e-03,
    1.84206997e-03, 2.32995181e-03, 2.94705170e-03, 3.72759372e-03,
    4.71486636e-03, 5.96362332e-03, 7.54312006e-03, 9.54095476e-03,
    1.20679264e-02, 1.52641797e-02, 1.93069773e-02, 2.44205309e-02,
    3.08884360e-02, 3.90693994e-02, 4.94171336e-02, 6.25055193e-02,
    7.90604321e-02, 1.00000000e-01,
])


@dataclass(frozen=True)
class Model:
    mass_system: float = M_SYSTEM
    mass_fraction_secondary: float = MU2
    separation_m: float = SEP_SYS
    primary_radius_m: float = 425.0
    secondary_radius_m: float = 75.0
    density_kg_m3: float = rho_dust
    q_pr: float = Qpr
    # Operational tolerances, not universal boundaries derived in the PDF.
    weak_force_limit: float = 0.1
    slow_rotation_limit: float = 0.1
    planar_tolerance_deg: float = 10.0
    linear_e_limit: float = 0.3
    satellite_fraction: float = 0.45
    jacobi_margin_factor: float = 10.0

    def __post_init__(self):
        for name in ('mass_system', 'separation_m', 'primary_radius_m',
                     'secondary_radius_m', 'density_kg_m3', 'weak_force_limit',
                     'slow_rotation_limit', 'linear_e_limit', 'jacobi_margin_factor'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not 0 < self.mass_fraction_secondary <= 0.5:
            raise ValueError('mass_fraction_secondary must be in (0, 0.5]')
        if not np.isfinite(self.q_pr) or self.q_pr < 0:
            raise ValueError('q_pr must be finite and nonnegative')
        if not 0 < self.satellite_fraction < 0.5:
            raise ValueError('satellite_fraction must be in (0, 0.5)')
        if not 0 < self.planar_tolerance_deg < 90:
            raise ValueError('planar_tolerance_deg must be in (0, 90)')


def load_particle_data(filepath):
    """Only load trusted local pickle files."""
    with open(filepath, 'rb') as stream:
        return pickle.load(stream)


def characteristic_radii(epsilon, nu, model=Model()):
    """Reference scales in metres; nu = SIGNED omega/Omega.

    r_c: circular prograde empirical chaos edge, Eq. 1.7 (HW99).
    r_kappa: quadrupole precession = Stark pumping, Eq. 1.8.
    r_sec_scale: |precession| = |omega|, section 1.5.3; only the matching
      apsidal rotation sense can resonate. No finite resonance for omega=0.
    r_F: monopole gravity = uniform force, Eq. 1.9.
    r_escape = r_F/4: circular, averaged quasi-static energy bound, Eq. 1.10.
    r_omega: Kepler mean motion = |omega|, Eq. 1.11.
    r_lambda: Stark pumping = |omega|, section 3.4.2.
    Zero force or frequency gives infinite scales where appropriate.
    """
    eps, freq = np.broadcast_arrays(np.asarray(epsilon, float), np.abs(nu))
    if np.any(~np.isfinite(eps)) or np.any(eps < 0) or np.any(~np.isfinite(freq)):
        raise ValueError('epsilon must be nonnegative and nu finite')
    a, mu = model.separation_m, model.mass_fraction_secondary
    with np.errstate(divide='ignore', invalid='ignore'):
        force_radius = a/np.sqrt(eps)
        return {
            'r_c_m': np.full(eps.shape, a*(1.60+4.12*mu-5.09*mu**2)),
            'r_kappa_m': a*(mu*(1-mu)/(2*eps))**0.25,
            'r_sec_scale_m': a*(3*mu*(1-mu)/(4*freq))**(2/7),
            'r_F_m': force_radius, 'r_escape_m': force_radius/4,
            'r_omega_m': a*freq**(-2/3),
            'r_lambda_m': np.where(eps > 0, a*4/9*(freq/eps)**2, np.inf),
        }


def orbital_elements(r, v, gm):
    """Two-body osculating elements, retaining unbound/parabolic states.

    q=h^2/[GM(1+e)] works for all conics, avoiding inf*0 at parabolic a.
    Q is infinite for unbound states. Energy sign alone is not escape proof.
    """
    r, v = np.asarray(r, float), np.asarray(v, float)
    distance = np.linalg.norm(r, axis=-1)
    if np.any(distance == 0):
        raise ValueError('orbital elements undefined at central body')
    h = np.cross(r, v)
    energy = np.sum(v*v, axis=-1)/2-gm/distance
    evec = np.cross(v, h)/gm-r/distance[..., None]
    e = np.linalg.norm(evec, axis=-1)
    parabolic = np.abs(energy) <= 8*np.finfo(float).eps*gm/distance
    with np.errstate(divide='ignore', invalid='ignore'):
        a = np.where(parabolic, np.inf, -gm/(2*energy))
    bound = (energy < 0) & ~parabolic
    q = np.sum(h*h, axis=-1)/(gm*(1+e))
    apo = np.where(bound, a*(1+e), np.inf)
    return dict(r=distance, h=h, energy=energy, evec=evec, e=e, a=a,
                q=q, apo=apo, bound=bound, parabolic=parabolic)


def collinear_points(mu):
    """Circular CR3BP L1/L2/L3 positions and C_J, in a=GM=1 units.

    Actual neck distances avoid applying the small-secondary Hill formula
    a*(m/3M)^(1/3) to the massive primary. Use bisection (no scipy needed).
    """
    def derivative(x):
        return x-(1-mu)*(x+mu)/abs(x+mu)**3-mu*(x-1+mu)/abs(x-1+mu)**3
    roots = []
    for lo, hi in ((-mu+1e-9, 1-mu-1e-9), (1-mu+1e-9, 3), (-3, -mu-1e-9)):
        flo = derivative(lo)
        for _ in range(100):
            mid = (lo+hi)/2
            if flo*derivative(mid) <= 0:
                hi = mid
            else:
                lo, flo = mid, derivative(mid)
        roots.append((lo+hi)/2)
    roots = np.array(roots)
    cj = roots**2+2*(1-mu)/abs(roots+mu)+2*mu/abs(roots-1+mu)
    return roots, cj


def analyze_snapshot(data, model=Model(), radius_override_m=None):
    """Every dust row of the FIRST stored frame; require explicit day=0.

    Rows: Didymos, Dimorphos, Sun, Earth, then dust. Columns:
    ID,x,y,z,vx,vy,vz in common inertial axes. Recenter both r and v on COM.
    """
    if 'day' not in data or np.asarray(data['day']).size == 0:
        raise ValueError('day metadata required to verify T0')
    day = float(np.asarray(data['day']).reshape(-1)[0])
    if not np.isfinite(day) or abs(day) > 1e-10:
        raise ValueError(f'first snapshot is day {day}, not T0 (day 0)')
    p = np.asarray(data['p_t'][0], dtype=float)
    if p.ndim != 2 or p.shape[1] != 7 or len(p) < 5 or not np.isfinite(p).all():
        raise ValueError('T0 frame requires finite [ID,x,y,z,vx,vy,vz] rows')
    ids = p[4:, 0]
    if np.any(ids != ids.astype(np.int64)) or len(np.unique(ids)) != len(ids):
        raise ValueError('dust IDs must be unique integers in each snapshot')
    radius = np.asarray(data['radius_dust'], float)
    if radius.ndim == 0 or radius.size == 1:
        radius = np.full(len(ids), float(radius.reshape(-1)[0]))
    if radius.shape != ids.shape or not np.isfinite(radius).all() or np.any(radius <= 0):
        raise ValueError('radius_dust must be positive scalar or one radius per dust')
    original_radius_range = [float(radius.min()), float(radius.max())]
    if radius_override_m is not None:
        override = np.asarray(radius_override_m, float)
        if override.ndim != 0 or not np.isfinite(override) or override <= 0:
            raise ValueError('radius_override_m must be a finite positive scalar')
        # Change ONLY the force-response grain radius. The caller's snapshot,
        # IDs, positions and velocities are reused without mutation.
        radius = np.full(len(ids), float(override))
    mu, a, gm = model.mass_fraction_secondary, model.separation_m, G*model.mass_system
    com = (1-mu)*p[0, 1:7]+mu*p[1, 1:7]
    state = p[:, 1:7]-com
    r, v = state[4:, :3], state[4:, 3:]
    br, bv = state[1, :3]-state[0, :3], state[1, 3:]-state[0, 3:]
    measured_sep = np.linalg.norm(br)
    bh = np.cross(br, bv)
    if np.linalg.norm(bh) == 0:
        raise ValueError('binary angular momentum is zero')
    zhat = bh/np.linalg.norm(bh)
    xhat = br/measured_sep
    yhat = np.cross(zhat, xhat)
    omega_bin = np.sqrt(gm/a**3)
    sr, sv = state[2, :3], state[2, 3:]
    dsun = np.linalg.norm(sr)
    if dsun == 0:
        raise ValueError('Sun coincides with binary COM')
    shat = sr/dsun
    sh = np.cross(sr, sv)
    if np.linalg.norm(sh) == 0:
        raise ValueError('solar direction rotation undefined')
    # Azimuthal rotation of projected force about BINARY normal. Keep sign:
    # the supplied snapshot's binary and heliocentric orbit counterrotate.
    projected_d2 = dsun**2-np.dot(sr, zhat)**2
    if projected_d2 <= 0:
        raise ValueError('force has no projection into binary plane')
    omega = np.dot(sh, zhat)/projected_d2
    nu = omega/omega_bin
    axes_angle = np.degrees(np.arccos(np.clip(abs(np.dot(sh, zhat))/np.linalg.norm(sh), 0, 1)))
    force_tilt = np.degrees(np.arcsin(np.clip(abs(np.dot(shat, zhat)), 0, 1)))
    fhat = -shat  # SRP points AWAY from the Sun.
    fplane = fhat-np.dot(fhat, zhat)*zhat
    fplane /= np.linalg.norm(fplane)
    # F is acceleration RELATIVE TO the binary barycentre. Uniform solar
    # gravity accelerates dust AND binary and cancels. Thus F=a_SRP,
    # 3*S*Qpr/(4*c*rho*s)*(AU/D)^2, NOT g_sun-a_SRP.
    # Solar gravity's differential tide is nonuniform: report it separately.
    # log1p/expm1 avoids cancellation in the exact differential acceleration.
    force = 3*S*model.q_pr/(4*c*model.density_kg_m3*radius)*(AU/dsun)**2
    eps = force*a*a/gm
    delta = (np.sum(r*r, axis=1)-2*(r @ sr))/dsun**2
    inv_delta = np.expm1(-1.5*np.log1p(delta))
    tide = G*M_SUN/dsun**3*(sr*inv_delta[:, None]-r*(1+inv_delta[:, None]))
    tide_acc = np.linalg.norm(tide, axis=1)
    srp_local = force*(dsun/np.linalg.norm(r-sr, axis=1))**2
    radii = characteristic_radii(eps, nu, model)
    el = orbital_elements(r, v, gm)
    local = [orbital_elements(r-state[i, :3], v-state[i, 3:], gm*f)
             for i, f in enumerate((1-mu, mu))]
    hnorm = np.linalg.norm(el['h'], axis=1)
    cos_i = np.divide(el['h'] @ zhat, hnorm, out=np.zeros_like(hnorm), where=hnorm > 0)
    inclination = np.degrees(np.arccos(np.clip(cos_i, -1, 1)))
    sense = np.sign(el['h'] @ zhat)
    planar = (np.minimum(inclination, 180-inclination) <= model.planar_tolerance_deg) & (hnorm > 0)
    # Eq. 1.7 is a prograde fit. Section 4.5's r_c/1.5 for retrograde
    # motion is only a heuristic; save both edges instead of hiding it.
    rc = radii['r_c_m']
    rc_used = np.where(sense < 0, rc/1.5, rc)
    weak = eps < model.weak_force_limit
    slow = abs(nu) < model.slow_rotation_limit
    binary_el = orbital_elements(br, bv, gm)
    circular = float(binary_el['e']) < 0.05 and abs(measured_sep/a-1) < 0.05
    axes_ok = axes_angle <= model.planar_tolerance_deg and force_tilt <= model.planar_tolerance_deg
    tide_ratio = tide_acc/(gm/el['r']**2)
    model_ok = weak & slow & planar & circular & axes_ok & (el['r']/dsun < 0.01) & (tide_ratio < 0.1)
    quasi = eps > abs(nu)**(4/3)
    # Eqs. 1.6 and 3.6-3.7: use OSCULATING a_p, not instantaneous radius.
    # Both quadrupole precession and Stark vector rate change sign with
    # orbital sense. This generalizes the PDF's same-sense convention.
    ap = np.where(el['bound'], el['a'], np.nan)
    with np.errstate(divide='ignore', invalid='ignore'):
        n = np.sqrt(gm/ap**3)
        gq = 0.75*n*mu*(1-mu)*(a/ap)**2
        ws = 1.5*force/(n*ap)
        detuning = sense*gq-omega
        ef_signed = np.divide(sense*ws, detuning, out=np.full_like(ws, np.inf),
                              where=detuning != 0)
        ef_signed = np.where(ws == 0, 0.0, ef_signed)
    ef = np.abs(ef_signed)
    # Algebraically |e0-ef*Fhat|, without infinity*zero at exact resonance.
    e_parallel = el['evec'] @ fplane
    e_perpendicular = np.sqrt(np.maximum(0, el['e']**2-e_parallel**2))
    free = np.hypot(e_parallel-ef_signed, e_perpendicular)
    emax = ef+free  # deliberately unclipped: expose small-e breakdown
    qsec = ap*(1-np.minimum(emax, 1))
    resonance = el['bound'] & (sense*omega > 0) & (abs(detuning) <= ws) & (ws > 0)
    linear_ok = (el['e'] <= model.linear_e_limit) & (ef <= model.linear_e_limit) & (emax <= model.linear_e_limit)
    # Binary-frame C_J, section 2.2. Approximate under external forcing.
    # Do not add an external potential term to this CR3BP diagnostic.
    vrot = v-omega_bin*np.cross(zhat, r)
    rplane2 = np.sum(r*r, axis=1)-(r @ zhat)**2
    cj = omega_bin**2*rplane2+2*gm*(1-mu)/local[0]['r']+2*gm*mu/local[1]['r']-np.sum(vrot*vrot, axis=1)
    neck_x, neck_cj = collinear_points(mu)
    neck_cj *= gm/a
    # S-type candidate: local bound orbit, q outside surface, Q within
    # 0.45 of nearest collinear neck, BOTH relevant necks closed, and
    # C_J margin >> forcing modulation 2*F*a. One snapshot cannot prove
    # capture. The 0.45 and margin factor are explicit adjustable choices.
    neck_sizes = a*np.array([min(neck_x[0]+mu, -mu-neck_x[2]),
                            min(1-mu-neck_x[0], neck_x[1]-(1-mu))])
    thresholds = [max(neck_cj[0], neck_cj[2]), max(neck_cj[0], neck_cj[1])]
    surfaces = [model.primary_radius_m, model.secondary_radius_m]
    satellite = []
    for i in range(2):
        satellite.append(local[i]['bound'] & (local[i]['apo'] < model.satellite_fraction*neck_sizes[i])
                         & (local[i]['q'] > surfaces[i])
                         & (cj-thresholds[i] > model.jacobi_margin_factor*2*force*a)
                         & weak & slow & circular)
    inside_body = (local[0]['r'] <= surfaces[0]) | (local[1]['r'] <= surfaces[1])
    # Force-frame Hamiltonian Eq. 1.5, instantaneous position and velocity.
    # Its quadrupole is coplanar, far-field; save applicability separately.
    cw = el['energy']-omega*(el['h'] @ zhat)-gm*mu*(1-mu)*a*a/(4*el['r']**3)-force*(r @ fhat)
    cs = -2*np.sqrt(gm*force)
    energetic = quasi & (force > 0) & (cw >= cs)
    circ_escape = el['bound'] & quasi & (ap >= radii['r_escape_m'])
    geom_escape = el['bound'] & quasi & (el['apo'] >= radii['r_F_m'])
    inside_chaotic = el['r'] < rc_used
    crossing = el['q'] <= rc_used
    protected_radial = el['bound'] & (ap > rc_used) & (ap < radii['r_kappa_m'])
    delayed = el['bound'] & (qsec <= rc_used)
    # Independent flags overlap. Primary label follows section 4.3 order,
    # with explicit body/unbound cases first. Frequency proximity is NEVER
    # called measured apsidal libration; MMR/co-orbitals need time series.
    labels = np.full(len(ids), 'protected_belt_candidate', dtype=object)
    labels[resonance] = 'apsidal_corotation_candidate'
    labels[delayed] = 'stark_delayed_scattering_candidate'
    labels[el['bound'] & (circ_escape | geom_escape | energetic)] = 'saddle_escape_candidate'
    labels[el['bound'] & (crossing | inside_chaotic)] = 'chaotic_zone_candidate'
    labels[~el['bound']] = 'two_body_unbound'
    labels[satellite[0]] = 'circumprimary_didymos_candidate'
    labels[satellite[1]] = 'circumprimary_dimorphos_candidate'
    labels[inside_body] = 'inside_body_at_T0'
    secular_valid = model_ok & el['bound'] & (ap > rc_used) & (ap < radii['r_omega_m']) & linear_ok
    fallback = (labels == 'protected_belt_candidate') & ~(protected_radial & secular_valid)
    labels[fallback] = 'circumbinary_unresolved'
    frame = pd.DataFrame({
        'ids': ids.astype(np.int64), 'radius_dust_m': radius,
        'x_binary_m': r @ xhat, 'y_binary_m': r @ yhat, 'z_binary_m': r @ zhat,
        'dist_dust_dsb': el['r'], 'speed_dust_dsb': np.linalg.norm(v, axis=1),
        'dist_dust_didy': local[0]['r'], 'dist_dust_dimor': local[1]['r'],
        'a_dsb': el['a'], 'e_dsb': el['e'], 'q_dsb_m': el['q'], 'Q_dsb_m': el['apo'],
        'energy_two_body_m2_s2': el['energy'], 'bound_two_body': el['bound'],
        'parabolic_two_body': el['parabolic'], 'inclination_deg': inclination,
        'rotation_sense': sense, 'a_didy_m': local[0]['a'], 'e_didy': local[0]['e'],
        'a_dimor_m': local[1]['a'], 'e_dimor': local[1]['e'],
        'e_force_x': el['evec'] @ fplane, 'e_force_y': el['evec'] @ np.cross(zhat, fplane),
        'F_srp_m_s2': force, 'F_srp_at_particle_m_s2': srp_local,
        'solar_tide_m_s2': tide_acc, 'solar_tide_to_binary_gravity': tide_ratio,
        'epsilon': eps, 'nu_signed': nu, **radii, 'r_c_used_m': rc_used,
        'n_rad_s': n, 'g_Q_signed_rad_s': sense*gq, 'omega_S_rad_s': ws,
        'detuning_rad_s': detuning, 'e_forced_linear': ef, 'e_free_linear': free,
        'e_max_linear': emax, 'q_min_linear_m': qsec,
        'C_J_m2_s2': cj, 'C_omega_m2_s2': cw, 'C_s_approx_m2_s2': cs,
        'inside_chaotic_zone_T0': inside_chaotic, 'chaotic_zone_crossing': crossing,
        'inside_precession_protected_radial_band': protected_radial,
        'near_apsidal_corotation': resonance,
        'circular_escape_threshold_exceeded': circ_escape,
        'apoapsis_reaches_force_radius': geom_escape, 'above_approx_saddle_energy': energetic,
        'stark_delayed_scattering_nominal': delayed,
        'circumprimary_didymos_candidate': satellite[0],
        'circumprimary_dimorphos_candidate': satellite[1],
        'weak_force': weak, 'nearly_coplanar': planar, 'quasi_static_at_force_radius': quasi,
        'uniform_force_model_applicable': model_ok, 'linear_secular_applicable': secular_valid,
        'regime_T0': labels,
    })
    metadata = {
        'day': day, 'n_particles': len(ids), 'model': asdict(model),
        'original_radius_range_m': original_radius_range,
        'radius_override_m': None if radius_override_m is None else float(radius_override_m),
        'analyzed_radius_range_m': [float(radius.min()), float(radius.max())],
        'mass_primary_kg': model.mass_system*(1-mu), 'mass_secondary_kg': model.mass_system*mu,
        'measured_binary_separation_m': measured_sep, 'binary_eccentricity': float(binary_el['e']),
        'Omega_rad_s': omega_bin, 'omega_force_signed_rad_s': omega, 'nu_signed': nu,
        'binary_period_s': 2*np.pi/omega_bin, 'solar_distance_m': dsun,
        'solar_axis_misalignment_deg': axes_angle, 'force_out_of_plane_deg': force_tilt,
        'corotation_matching_sense': 'prograde' if omega > 0 else 'retrograde' if omega < 0 else 'none',
        'collinear_x_over_separation': neck_x.tolist(), 'C_J_necks_m2_s2': neck_cj.tolist(),
        'satellite_neck_distances_m': neck_sizes.tolist(),
        'regime_counts': {name: int((frame.regime_T0 == name).sum()) for name in PALETTE},
        'flag_counts': {key: int(frame[key].sum()) for key in frame if frame[key].dtype == bool},
        'radius_ranges_m': {key: [float(np.min(val)), float(np.max(val))] for key, val in radii.items()},
        'epsilon_range': [float(eps.min()), float(eps.max())],
        'limitations': [
            'Single-snapshot candidates do not establish survival, escape, chaos or resonant libration.',
            'Uniform solar gravity cancels in COM frame; F is SRP, with solar tide reported separately.',
            'r_c uses the reference HW99 prograde fit extrapolated below calibrated mu>=0.1; retrograde r_c/1.5 is heuristic.',
            'r_sec_scale is a frequency scale: resonance requires signed apsidal rate matching signed omega.',
            'Coplanar circular uniform weak-force theory is inapplicable when its per-particle flags fail.',
            'e_max_linear is not a physical eccentricity prediction when small-e approximation fails.',
            'Saddle energy and r_F/4 are quasi-static approximations; open channel does not guarantee escape.',
            'Co-orbital and mean-motion-resonance membership requires a time series; not inferred at T0.',
        ],
    }
    return frame, metadata


def calculate_regime(filepath, model=Model(), radius_override_m=None):
    """Public entry point: DataFrame with one row per initial dust particle."""
    return analyze_snapshot(load_particle_data(filepath), model, radius_override_m)[0]


PALETTE = {
    'inside_body_at_T0': '#171717', 'two_body_unbound': '#808b96',
    'chaotic_zone_candidate': '#d1495b', 'saddle_escape_candidate': '#9467bd',
    'stark_delayed_scattering_candidate': '#e59432', 'apsidal_corotation_candidate': '#2878b5',
    'protected_belt_candidate': '#159b8e', 'circumbinary_unresolved': '#adb83c',
    'circumprimary_didymos_candidate': '#603d20', 'circumprimary_dimorphos_candidate': '#c66cac',
}


def plot_phase_diagram(frame, metadata, output_path, max_points=100000):
    """Parameter/radius and signed-a/e diagrams with real particle data.

    Deterministic per-class sampling ONLY affects display. Output table and
    counts include every particle. Multi-size data keep per-particle limits.
    """
    if max_points < 1:
        raise ValueError('max_points must be positive')
    a = metadata['model']['separation_m']
    model = Model(**metadata['model'])
    rng = np.random.default_rng(0)
    indices = []
    for _, group in frame.groupby('regime_T0', sort=True):
        count = max(1, int(max_points*len(group)/len(frame)))
        indices.extend(rng.choice(group.index, min(count, len(group)), replace=False))
    sample = frame.loc[indices]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.3), layout='constrained')
    ax, bx = axes
    positive = frame.epsilon[frame.epsilon > 0]
    lo = min(1e-8, positive.min()/10) if len(positive) else 1e-8
    hi = max(1e-2, positive.max()*10) if len(positive) else 1e-2
    eps_grid = np.geomspace(lo, hi, 700)
    scales = characteristic_radii(eps_grid, metadata['nu_signed'], model)
    for key, label, color, style in (
        ('r_c_m', r'$r_c$ (prograde HW99)', '#d1495b', '-'),
        ('r_kappa_m', r'$r_\kappa$', '#159b8e', '-'),
        ('r_sec_scale_m', r'$r_{sec}$ (matching sense)', '#2878b5', '--'),
        ('r_escape_m', r'$r_F/4$ (quasi-static)', '#9467bd', '--'),
        ('r_F_m', r'$r_F$', '#9467bd', '-'),
        ('r_omega_m', r'$r_\omega$', '#333333', ':'),
    ):
        y = scales[key]/a
        if np.isfinite(y).any():
            ax.plot(eps_grid, y, label=label, color=color, ls=style, lw=1.6)
    ax.fill_between(eps_grid, scales['r_c_m']/a, scales['r_kappa_m']/a,
                    where=scales['r_kappa_m'] > scales['r_c_m'], color='#159b8e', alpha=0.1)
    if hi > model.weak_force_limit:
        ax.axvspan(max(lo, model.weak_force_limit), hi, color='#777777', alpha=0.1)
    ax.axvline(abs(metadata['nu_signed'])**(4/3), color='#555555', ls=':', lw=1)
    ax.set(xscale='log', yscale='log', xlim=(lo, hi),
           ylim=(0.01, max(100, min(1e5, frame.dist_dust_dsb.max()/a*2))),
           xlabel=r'Uniform SRP strength $\epsilon=Fa_{bin}^2/(GM)$',
           ylabel=r'Radius / $a_{bin}$', title=r'Characteristic radii and positions at $T_0$')
    ax.text(0.98, 0.025, 'Gray shading: weak-force assumption fails',
            transform=ax.transAxes, ha='right', fontsize=8, color='#555555')
    finite_a = frame.a_dsb[np.isfinite(frame.a_dsb)]
    amax = max(100, min(1e6, float(np.quantile(abs(finite_a/a), 0.999))*2)) if len(finite_a) else 100
    x = np.geomspace(0.01, amax, 1500)
    rc = scales['r_c_m'][0]/a
    bx.plot(x, 1-rc/x, color='#d1495b', lw=1.5, label=r'$q=r_c$ (prograde)')
    bx.plot(-x, 1+rc/x, color='#d1495b', ls=':', lw=1, label=r'Hyperbolic $q=r_c$')
    bx.fill_between(x, np.maximum(0, 1-rc/x), 1, color='#d1495b', alpha=0.06)
    if frame.epsilon.nunique() == 1:
        rs = characteristic_radii(frame.epsilon.iloc[0], metadata['nu_signed'], model)
        for key, label, color in (('r_kappa_m', r'$r_\kappa$', '#159b8e'),
                                  ('r_sec_scale_m', r'$r_{sec}$', '#2878b5'),
                                  ('r_escape_m', r'$r_F/4$', '#9467bd')):
            val = float(rs[key])/a
            if np.isfinite(val):
                bx.axvline(val, color=color, ls='--', lw=1, label=label)
        rf = float(rs['r_F_m'])/a
        if np.isfinite(rf):
            bx.plot(x, rf/x-1, color='#9467bd', ls=':', lw=1, label=r'$Q=r_F$')
    for name, group in sample.groupby('regime_T0', sort=True):
        color = PALETTE[name]
        ax.scatter(group.epsilon, group.dist_dust_dsb/a, s=3, c=color, alpha=0.22,
                   zorder=3 if name == 'two_body_unbound' else 4, rasterized=True)
        finite = np.isfinite(group.a_dsb)
        bx.scatter(group.a_dsb[finite]/a, group.e_dsb[finite], s=3, c=color, alpha=0.3,
                   rasterized=True, label=f"{name.replace('_', ' ')} ({metadata['regime_counts'][name]:,})")
    bx.axhline(1, color='#444444', ls='--', lw=1)
    bx.set(xscale='symlog', yscale='symlog', xlim=(-amax, amax),
           ylim=(0, max(3, min(1e4, frame.e_dsb.max()*1.1))),
           xlabel=r'Signed osculating $a_p/a_{bin}$ (negative = hyperbolic)',
           ylabel=r'Osculating eccentricity $e_0$', title='Initial elements and nominal regime candidates')
    # The hyperbolic eccentricity range can hide the bound population.
    # Add a clearly labeled zoom using the same actual classified particles.
    if sample.bound_two_body.any():
        inset = bx.inset_axes([0.55, 0.55, 0.42, 0.4])
        for name, group in sample[sample.bound_two_body].groupby('regime_T0', sort=True):
            inset.scatter(group.a_dsb/a, group.e_dsb, s=2, color=PALETTE[name], alpha=0.2)
        inset.plot(x, 1-rc/x, color='#d1495b', lw=1)
        inset.set(xscale='log', xlim=(0.2, 30), ylim=(0, 1),
                  xlabel=r'$a_p/a_{bin}$', ylabel=r'$e_0$', title='Bound-orbit zoom')
        inset.tick_params(labelsize=7)
        inset.xaxis.label.set_size(8)
        inset.yaxis.label.set_size(8)
        inset.title.set_fontsize(9)
        inset.grid(alpha=0.15)
    clipped = ((abs(sample.a_dsb/a) > amax) |
               (sample.e_dsb > bx.get_ylim()[1]) | ~np.isfinite(sample.a_dsb)).sum()
    bx.text(0.98, 0.02, f'{clipped:,} sampled points outside main axes or infinite a',
            transform=bx.transAxes, ha='right', fontsize=8, color='#555555')
    for axis in axes:
        axis.grid(alpha=0.18, which='major')
        axis.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), fontsize=8, ncol=2, markerscale=3)
    invalid = len(frame)-int(frame.uniform_force_model_applicable.sum())
    fig.suptitle(f"Didymos T0: {len(frame):,} particles; {len(sample):,} displayed; "
                 f"{invalid:,} outside model assumptions\n"
                 f"Grain radius {frame.radius_dust_m.min():.3g}-{frame.radius_dust_m.max():.3g} m; "
                 f"signed force rotation nu = {metadata['nu_signed']:.3g}; "
                 'candidate labels do not establish long-term fate', fontsize=12)
    fig.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)


def write_report(metadata, output_path):
    m = metadata
    text = ['# Initial orbital regime analysis', '', f"Particles: {m['n_particles']:,}; snapshot day: {m['day']:g}.", '',
            f"Analyzed grain radius range: {m['analyzed_radius_range_m'][0]:.8g} to {m['analyzed_radius_range_m'][1]:.8g} m (radius, not diameter).",
            f"Binary masses: {m['mass_primary_kg']:.8g} and {m['mass_secondary_kg']:.8g} kg.",
            f"Signed omega/Omega = {m['nu_signed']:.8g}; matching corotation sense: {m['corotation_matching_sense']}.",
            f"Solar/binary axis misalignment: {m['solar_axis_misalignment_deg']:.3f} deg; force out of plane: {m['force_out_of_plane_deg']:.3f} deg.",
            f"Uniform-force epsilon range: {m['epsilon_range'][0]:.6g} to {m['epsilon_range'][1]:.6g}.", '',
            '## Characteristic radii', '', '| Scale | Minimum (m) | Maximum (m) |', '|---|---:|---:|']
    text.extend(f'| {key} | {val[0]:.6g} | {val[1]:.6g} |' for key, val in m['radius_ranges_m'].items())
    text.extend(['', '## Nominal T0 classification', '', '| Candidate | Count | Fraction |', '|---|---:|---:|'])
    text.extend(f"| {key} | {count:,} | {count/m['n_particles']:.4%} |" for key, count in m['regime_counts'].items())
    text.extend(['', '## Independent flags (overlapping)', '', '| Flag | Count |', '|---|---:|'])
    text.extend(f'| {key} | {count:,} |' for key, count in m['flag_counts'].items())
    text.extend(['', '## Interpretation', '',
                 'The spatial chaotic-zone flag uses r(T0); the crossing flag uses osculating periapsis q. These answer different questions. An unbound particle may also start inside the chaotic zone.', '',
                 'Protected-belt candidates must pass radial and linear secular tests within the stated model assumptions. Other candidate labels are nominal inequalities. A frequency match is not evidence of apsidal libration.', ''])
    if m['epsilon_range'][0] >= m['model']['weak_force_limit']:
        text.extend(['Every grain exceeds the selected weak-force threshold. Secular and escape scales are formal extrapolations here and do not justify a stable circumbinary population. Full binary + SRP + solar-tide integrations are needed to establish fate.', ''])
    text.extend(['## Assumptions and limitations', ''])
    text.extend(f'- {item}' for item in m['limitations'])
    text.extend(['', 'Reference: Literatures/nbody_rotating_force.pdf, sections 1.3-1.5, 2.2-2.3, 3.4 and 4.3-4.5.',
                 'HW99 calibration range: https://arxiv.org/abs/astro-ph/9809315', ''])
    Path(output_path).write_text('\n'.join(text))


def finite_json(value):
    """Map infinite scales to null for standard-compliant JSON output."""
    if isinstance(value, dict):
        return {key: finite_json(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(val) for val in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value


def load_sweep_classifications(path, size_index):
    """Decode all particle labels/overlapping flags for one sweep size.

    The archive stores an explicit radius axis and ID axis, uint8 labels and
    bit-packed flags. No pickle/object arrays are used. The shared elements
    table can be joined on ids to recover the full T0 state diagnostics.
    """
    with np.load(path, allow_pickle=False) as archive:
        if int(archive['schema_version']) != 1:
            raise ValueError('unsupported classification-sweep schema')
        radii = archive['radii_m']
        if not isinstance(size_index, (int, np.integer)) or not 0 <= size_index < len(radii):
            raise IndexError('size_index must select an existing radius')
        ids = archive['particle_ids']
        names = archive['regime_names']
        codes = archive['regime_code'][size_index]
        flags = np.unpackbits(archive['flags_packed'][size_index], axis=-1,
                              count=len(ids), bitorder='little').astype(bool)
        frame = pd.DataFrame({'ids': ids, 'radius_dust_m': radii[size_index],
                              'regime_T0': names[codes]})
        for name, values in zip(archive['flag_names'], flags):
            frame[str(name)] = values
    return frame


def plot_size_sweep(summary, samples, metadata, output_path):
    """Size-dependent boundaries plus fixed-launch-state particle overlays.

    The SAME sampled IDs are shown at every radius. Fractions use all IDs,
    not the plot sample. A size-dependent radial band is not an orbit's fate.
    """
    a = metadata['model']['separation_m']
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), layout='constrained')
    spatial, elements, fractions, diagnostics = axes.flat
    for axis in (spatial, elements):
        for key, label, color, style in (
            ('r_c_m', r'$r_c$ (prograde)', '#d1495b', '-'),
            ('r_kappa_m', r'$r_\kappa$', '#159b8e', '-'),
            ('r_sec_scale_m', r'$r_{sec}$ (matching sense)', '#2878b5', '--'),
            ('r_escape_m', r'$r_F/4$', '#9467bd', '--'),
            ('r_F_m', r'$r_F$', '#9467bd', '-'),
            ('r_omega_m', r'$r_\omega$', '#444444', ':'),
        ):
            axis.plot(summary.radius_dust_m, summary[key]/a, color=color,
                      ls=style, lw=1.5, label=label, zorder=4)
        axis.fill_between(summary.radius_dust_m, summary.r_c_m/a, summary.r_kappa_m/a,
                          where=summary.r_kappa_m > summary.r_c_m, color='#159b8e', alpha=0.1)
    for name, group in samples.groupby('regime_T0', sort=True):
        order = 2 if name == 'two_body_unbound' else 3
        spatial.scatter(group.radius_dust_m, group.dist_dust_dsb/a,
                        color=PALETTE[name], s=2, alpha=0.12, zorder=order)
        bound = group[group.bound_two_body]
        elements.scatter(bound.radius_dust_m, bound.a_dsb/a,
                         color=PALETTE[name], s=2, alpha=0.18, zorder=order)
    spatial.set(xscale='log', yscale='log', ylabel=r'Position $r(T_0)/a_{bin}$',
                title='Characteristic radii and initial particle positions')
    elements.set(xscale='log', yscale='log', ylabel=r'Bound osculating $a_p/a_{bin}$',
                 title='Bound initial orbits and nominal radial scales')
    spatial.set_ylim(0.03, max(100, samples.dist_dust_dsb.max()/a*1.1))
    elements.set_ylim(0.03, max(100, float(np.quantile(samples.loc[samples.bound_two_body, 'a_dsb']/a, 0.999)))
                      if samples.bound_two_body.any() else 100)
    for axis in (spatial, elements):
        axis.legend(fontsize=8, ncol=2, loc='upper left')
    count_columns = [name for name in PALETTE if summary['regime__'+name].max() > 0]
    fractions.stackplot(summary.radius_dust_m,
                        *[100*summary['regime__'+name]/metadata['n_particles'] for name in count_columns],
                        colors=[PALETTE[name] for name in count_columns],
                        labels=[name.replace('_', ' ') for name in count_columns], alpha=0.85)
    fractions.set(xscale='log', ylim=(0, 100), ylabel='All particles [%]',
                  title='Primary T0 labels (all particles at each size)')
    fractions.legend(fontsize=8, loc='center right')
    for key, label, color, style in (
        ('inside_precession_protected_radial_band', 'In nominal precession radial band', '#159b8e', '-'),
        ('inside_chaotic_zone_T0', 'Spatially inside chaotic zone', '#d1495b', '-'),
        ('chaotic_zone_crossing', 'Periapsis crosses chaotic edge', '#d1495b', '--'),
        ('near_apsidal_corotation', 'Signed corotation frequency candidate', '#2878b5', ':'),
        ('circular_escape_threshold_exceeded', 'Above circular escape threshold', '#e59432', '-'),
        ('apoapsis_reaches_force_radius', 'Apoapsis reaches force radius', '#603d20', '--'),
        ('above_approx_saddle_energy', 'Above approximate saddle energy', '#9467bd', '--'),
        ('weak_force', 'Weak-force test passes', '#333333', '--'),
        ('uniform_force_model_applicable', 'All uniform-model tests pass', '#9467bd', '-'),
    ):
        diagnostics.plot(summary.radius_dust_m, 100*summary['flag__'+key]/metadata['n_particles'],
                         label=label, color=color, ls=style, lw=1.5)
    diagnostics.set(xscale='log', ylim=(-3, 103), ylabel='All particles [%]',
                    title='Overlapping diagnostics (radial band does not imply protection)')
    diagnostics.legend(fontsize=8, loc='center right')
    weak_boundary = summary.radius_dust_m.iloc[0]*summary.epsilon.iloc[0]/metadata['model']['weak_force_limit']
    for axis in axes.flat:
        axis.set_xlabel('Grain radius [m]')
        axis.set_xlim(summary.radius_dust_m.min(), summary.radius_dust_m.max())
        axis.grid(alpha=0.16)
        if summary.radius_dust_m.min() < weak_boundary:
            axis.axvspan(summary.radius_dust_m.min(), min(weak_boundary, summary.radius_dust_m.max()),
                         color='#999999', alpha=0.12, zorder=0)
    fig.suptitle(f"Fixed T0 launch states: {metadata['n_particles']:,} particles x {len(summary)} sizes\n"
                 f"Same {len(samples)//len(summary):,} sampled IDs per size; all IDs classified. "
                 'Gray shading: weak-force test fails.', fontsize=13)
    fig.savefig(output_path, dpi=180, bbox_inches='tight')
    plt.close(fig)


def run_size_sweep(data, output_dir, model=Model(), radii_m=DEFAULT_RADII_M, max_plot_points=100000):
    """Classify EVERY launch state at EVERY supplied size, with compact output.

    Elements/solar tides do not depend on size, so store them once. Store all
    per-size labels and independent boolean regimes losslessly in a compressed
    NPZ with explicit axes; avoid duplicating multi-GB tables of identical
    elements. Only the scatter display is sampled. Summary rows contain F,
    epsilon, every characteristic radius, all label counts and all flag counts.
    """
    radii = np.asarray(radii_m, float)
    if radii.ndim != 1 or len(radii) < 2 or not np.isfinite(radii).all() or np.any(radii <= 0) or np.any(np.diff(radii) <= 0):
        raise ValueError('sweep radii must be a strictly increasing positive finite vector of length >=2')
    if max_plot_points < len(radii):
        raise ValueError('max_plot_points must allow at least one particle per size')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, samples, per_size = [], [], []
    names = list(PALETTE)
    for index, radius in enumerate(radii):
        frame, meta = analyze_snapshot(data, model, radius_override_m=radius)
        if index == 0:
            ids = frame.ids.to_numpy(copy=True)
            flag_names = [key for key in frame if frame[key].dtype == bool]
            codes = np.empty((len(radii), len(ids)), dtype=np.uint8)
            packed = np.empty((len(radii), len(flag_names), (len(ids)+7)//8), dtype=np.uint8)
            sample_indices = np.sort(np.random.default_rng(0).choice(
                len(ids), min(len(ids), max_plot_points//len(radii)), replace=False))
            shared_columns = ['ids', 'x_binary_m', 'y_binary_m', 'z_binary_m',
                              'dist_dust_dsb', 'speed_dust_dsb', 'dist_dust_didy', 'dist_dust_dimor',
                              'a_dsb', 'e_dsb', 'q_dsb_m', 'Q_dsb_m', 'energy_two_body_m2_s2',
                              'bound_two_body', 'parabolic_two_body', 'inclination_deg', 'rotation_sense',
                              'a_didy_m', 'e_didy', 'a_dimor_m', 'e_dimor', 'e_force_x', 'e_force_y',
                              'solar_tide_m_s2', 'solar_tide_to_binary_gravity', 'C_J_m2_s2']
            frame[shared_columns].to_csv(out/'shared_initial_elements.csv.gz', index=False, float_format='%.10g')
        if not np.array_equal(frame.ids, ids):
            raise ValueError('particle ID axis changed during size sweep')
        codes[index] = pd.Categorical(frame.regime_T0, categories=names).codes
        packed[index] = np.packbits(frame[flag_names].to_numpy().T, axis=-1, bitorder='little')
        row = {'size_index': index, 'radius_dust_m': radius,
               'epsilon': float(frame.epsilon.iloc[0]), 'F_srp_m_s2': float(frame.F_srp_m_s2.iloc[0]),
               **{key: val[0] for key, val in meta['radius_ranges_m'].items()},
               **{'regime__'+key: val for key, val in meta['regime_counts'].items()},
               **{'flag__'+key: val for key, val in meta['flag_counts'].items()}}
        rows.append(row)
        samples.append(frame.iloc[sample_indices][['ids', 'radius_dust_m', 'dist_dust_dsb',
                                                  'a_dsb', 'bound_two_body', 'regime_T0']].copy())
        per_size.append(meta)
        print(f'Size {index+1}/{len(radii)}: radius={radius:.8g} m, epsilon={row["epsilon"]:.6g}', flush=True)
        del frame
    summary = pd.DataFrame(rows)
    summary.to_csv(out/'size_sweep_summary.csv', index=False, float_format='%.12g')
    np.savez_compressed(out/'classifications_by_size.npz', schema_version=np.array(1),
                        radii_m=radii, particle_ids=ids, regime_names=np.asarray(names),
                        flag_names=np.asarray(flag_names), regime_code=codes, flags_packed=packed)
    metadata = {'n_particles': len(ids), 'n_sizes': len(radii), 'n_particle_size_pairs': len(ids)*len(radii),
                'model': asdict(model), 'source_radius_range_m': per_size[0]['original_radius_range_m'],
                'per_size': per_size,
                'storage': 'regime_code[size,particle]; flags_packed[size,flag,packed_particle], little bit order',
                'same_launch_states_all_sizes': True}
    (out/'size_sweep_metadata.json').write_text(json.dumps(finite_json(metadata), indent=2, allow_nan=False)+'\n')
    plot_size_sweep(summary, pd.concat(samples, ignore_index=True), metadata, out/'phase_diagram_size_sweep.png')
    write_size_sweep_report(summary, metadata, out/'analysis_size_sweep.md')
    return summary, metadata


def write_size_sweep_report(summary, metadata, output_path):
    first, last = summary.iloc[0], summary.iloc[-1]
    per_size = metadata['per_size']
    same_labels = all(item['regime_counts'] == per_size[0]['regime_counts'] for item in per_size)
    lines = ['# Grain-size sweep with identical initial conditions', '',
             f"{metadata['n_particles']:,} launch states x {metadata['n_sizes']} radii = {metadata['n_particle_size_pairs']:,} classified particle-size pairs.", '',
             'Only grain radius changes. Particle IDs, positions, velocities, masses and solar geometry remain fixed. Listed sizes are radii in metres, as in the original snapshot.', '',
             '## Endpoint comparison', '', '| Quantity | Smallest radius | Largest radius |', '|---|---:|---:|']
    for key in ('radius_dust_m', 'epsilon', 'F_srp_m_s2', 'r_c_m', 'r_kappa_m', 'r_sec_scale_m', 'r_F_m', 'r_escape_m', 'r_omega_m'):
        lines.append(f'| {key} | {first[key]:.8g} | {last[key]:.8g} |')
    lines.extend(['', '## Classification and interpretation', ''])
    if same_labels:
        lines.extend(['Primary T0 label counts are identical across this size grid:', ''])
        lines.extend(f'- {name}: {count:,} ({count/metadata["n_particles"]:.4%})'
                     for name, count in per_size[0]['regime_counts'].items())
    else:
        lines.append('Primary-label counts vary with size; see the complete per-size summary CSV and phase diagram.')
    lines.extend(['', 'Identical initial positions and velocities give identical osculating energies, eccentricities and periapses at every grain size. SRP falls as 1/s, r_kappa grows as s^(1/4), and r_F and r_F/4 grow as sqrt(s). The chaotic edge and apsidal-corotation frequency scale are size-independent. This analysis changes T0 force-response diagnostics; it does not reuse a small-grain trajectory as a large-grain trajectory.', '',
                  f"The solar/binary axis misalignment remains {per_size[0]['solar_axis_misalignment_deg']:.3f} degrees and force tilt remains {per_size[0]['force_out_of_plane_deg']:.3f} degrees. Corotation can match only {per_size[0]['corotation_matching_sense']} apsidal rotation in these signed coordinates.", '',
                  'The independent radial-band flag can change without changing the primary label: an orbit already crossing the chaotic edge does not become protected solely because a_p falls below r_kappa. Frequency proximity also does not establish libration.', '',
                  '## Files and decoding', '',
                  '- size_sweep_summary.csv: radii, force strengths, length scales, all label counts and all overlapping-flag counts at every size.',
                  '- classifications_by_size.npz: every particle label and every independent boolean diagnostic, with explicit size/ID axes and bit-packed flags.',
                  '- shared_initial_elements.csv.gz: size-independent initial elements and solar tides, stored once.',
                  '- size_sweep_metadata.json: model choices and full per-size metadata.',
                  '- phase_diagram_size_sweep.png: the same sampled launch IDs overlaid at each size; counts use all particles.', '',
                  'Decode one size with load_sweep_classifications(path, size_index); join shared elements on ids if needed. No classification rows are dropped by plot sampling.', '',
                  '## Applicability', ''])
    weak_sizes = summary.loc[summary['flag__weak_force'] == metadata['n_particles'], 'radius_dust_m']
    if len(weak_sizes):
        lines.extend([f'All grains pass the selected epsilon < {metadata["model"]["weak_force_limit"]:g} weak-force test from radius {weak_sizes.iloc[0]:.8g} m onward on this grid.', ''])
    if (summary['flag__uniform_force_model_applicable'] == 0).all():
        lines.extend(['No particle passes every uniform-force-model applicability test at any supplied size.', ''])
        if per_size[0]['solar_axis_misalignment_deg'] > metadata['model']['planar_tolerance_deg']:
            lines.extend([f'In particular, the solar/binary axis misalignment of {per_size[0]["solar_axis_misalignment_deg"]:.3f} degrees exceeds the selected {metadata["model"]["planar_tolerance_deg"]:g}-degree alignment tolerance for every size. Larger grains remove the strong-force failure but do not change this geometric limitation. This tolerance is an operational conservative screen, not a measured instability boundary.', ''])
    lines.extend(['## Size-dependent diagnostic counts', '', '| Flag | Smallest radius | Largest radius |', '|---|---:|---:|'])
    for key in ('inside_precession_protected_radial_band', 'near_apsidal_corotation',
                'circular_escape_threshold_exceeded', 'apoapsis_reaches_force_radius',
                'above_approx_saddle_energy', 'uniform_force_model_applicable'):
        lines.append(f'| {key} | {int(first["flag__"+key]):,} | {int(last["flag__"+key]):,} |')
    lines.extend(['', 'These are overlapping nominal diagnostics, independent of primary-label precedence. In particular, entering the radial band is not a protected-orbit classification.', '', '## Model limitations', ''])
    lines.extend('- '+item for item in per_size[0]['limitations'])
    lines.append('')
    Path(output_path).write_text('\n'.join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path, help='Trusted day_0 snapshot pickle(s)')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).parent/'results')
    parser.add_argument('--mass-system', type=float, default=M_SYSTEM)
    parser.add_argument('--mass-fraction-secondary', type=float, default=MU2)
    parser.add_argument('--separation-m', type=float, default=SEP_SYS)
    parser.add_argument('--max-plot-points', type=int, default=100000)
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument('--radius-m', type=float, help='Override grain radius without changing T0 launch states')
    sizes.add_argument('--size-sweep', action='store_true', help='Use the 50 specified radii from 1 um to 10 cm')
    args = parser.parse_args(argv)
    model = Model(mass_system=args.mass_system, mass_fraction_secondary=args.mass_fraction_secondary,
                  separation_m=args.separation_m)
    # Per-input directories preserve run-local IDs between dust-size runs.
    if len({path.stem for path in args.inputs}) != len(args.inputs):
        parser.error('input filenames must have unique stems (run identifiers)')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in args.inputs:
        print(f'Analyzing {path} ...', flush=True)
        data = load_particle_data(path)
        if args.size_sweep:
            out = args.output_dir/(path.stem+'_size_sweep')
            _, metadata = run_size_sweep(data, out, model, max_plot_points=args.max_plot_points)
            print(f"Saved {metadata['n_particle_size_pairs']:,} classifications and size-sweep diagram to {out}", flush=True)
            continue
        frame, metadata = analyze_snapshot(data, model, args.radius_m)
        suffix = '' if args.radius_m is None else f'_radius_{args.radius_m:.8g}m'
        out = args.output_dir/(path.stem+suffix)
        out.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out/'particles_T0.csv.gz', index=False, float_format='%.10g')
        (out/'summary.json').write_text(json.dumps(finite_json(metadata), indent=2, allow_nan=False)+'\n')
        write_report(metadata, out/'analysis.md')
        plot_phase_diagram(frame, metadata, out/'phase_diagram_T0.png', args.max_plot_points)
        print(json.dumps(metadata['regime_counts'], indent=2), flush=True)
        print(f'Saved {len(frame):,} rows and phase diagram to {out}', flush=True)


if __name__ == '__main__':
    main()
