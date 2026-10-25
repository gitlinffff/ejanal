"""Full planar binary + constant conservative acceleration F in the +x direction.

Units default to G=M_system=a_binary=1, so Omega=1 and T_binary=2*pi.
The circular binary is prescribed analytically; only the massless test particle
feels F. Integrate its inertial DSB motion without averaging or softening.
"""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.integrate import solve_ivp


# ------------------------- CHANGE PARAMETERS HERE -------------------------
@dataclass(frozen=True)
class Parameters:
    G: float = 1.0
    mass_system: float = 1.0
    separation: float = 1.0
    mu2: float = 0.0086513
    force: float = 1e-6                 # acceleration, constant in inertial +x
    binary_phase: float = 0.0           # radians at t=0
    rtol: float = 2e-10
    atol: float = 2e-12
    max_step_periods: float = 0.5        # upper step bound / binary period
    outer_stop_radius: float = 200.0    # in binary separations; numerical cutoff
    encounter_stop_radius: float = 1e-4 # distance to either point mass / separation

    def __post_init__(self):
        for key in ('G', 'mass_system', 'separation', 'rtol', 'atol',
                    'max_step_periods', 'outer_stop_radius', 'encounter_stop_radius'):
            if not np.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not 0 < self.mu2 <= 0.5 or not np.isfinite(self.force) or self.force < 0:
            raise ValueError('require 0<mu2<=0.5 and finite force>=0')
        if not np.isfinite(self.binary_phase):
            raise ValueError('binary_phase must be finite')

    @property
    def gm(self):
        return self.G*self.mass_system

    @property
    def omega(self):
        return math.sqrt(self.gm/self.separation**3)

    @property
    def period(self):
        return 2*math.pi/self.omega

    @property
    def epsilon(self):
        return self.force*self.separation**2/self.gm

    @property
    def r_kappa(self):
        # PDF Eq. 1.8: quadrupole precession = Stark eccentricity pumping.
        return self.separation*(self.mu2*(1-self.mu2)/(2*self.epsilon))**0.25 if self.force else np.inf

    @property
    def r_c(self):
        # PDF Eq. 1.7: nominal prograde chaotic edge (empirical, approximate).
        mu = self.mu2
        return self.separation*(1.60+4.12*mu-5.09*mu*mu)


PARAMETERS = Parameters()
# name, initial radius/r_kappa, integration duration in BINARY periods.
# Every launch is at +x, with +y Kepler circular speed sqrt(GM/r0).
CASES = [('protected', 0.50, 50000),
         ('breathing', 1.01, 160000),
         ('scattering', 1.40, 80000)]
OUTPUT_DIR = Path(__file__).parent/'binary_stark_results'
# -------------------------------------------------------------------------


def binary_state(t, p=PARAMETERS):
    """Return primary positions/velocities; works for scalar or array time."""
    angle = p.omega*np.asarray(t)+p.binary_phase
    radial = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    tangent = np.stack((-np.sin(angle), np.cos(angle)), axis=-1)
    r1, r2 = -p.mu2*p.separation*radial, (1-p.mu2)*p.separation*radial
    return r1, r2, -p.mu2*p.separation*p.omega*tangent, (1-p.mu2)*p.separation*p.omega*tangent


def make_rhs(p=PARAMETERS):
    """Newtonian point-mass gravity plus (F,0), with a work-balance monitor.

    F is conservative: Phi_ext=-F*x. But particle energy is NOT conserved
    because the prescribed binary potential depends on time. The fifth
    state integrates partial(Phi_binary)/partial(t), so H(t)-H(0)-W(t)
    should stay near zero. It is a numerical check, not a new force term.
    """
    gm1, gm2, a, mu, omega = p.gm*(1-p.mu2), p.gm*p.mu2, p.separation, p.mu2, p.omega

    def rhs(t, state):
        x, y, vx, vy, _ = state
        c, s = math.cos(omega*t+p.binary_phase), math.sin(omega*t+p.binary_phase)
        dx1, dy1 = x+mu*a*c, y+mu*a*s
        dx2, dy2 = x-(1-mu)*a*c, y-(1-mu)*a*s
        f1 = gm1*(dx1*dx1+dy1*dy1)**-1.5
        f2 = gm2*(dx2*dx2+dy2*dy2)**-1.5
        power = (-f1*(dx1*mu*a*omega*s-dy1*mu*a*omega*c)
                 -f2*(-dx2*(1-mu)*a*omega*s+dy2*(1-mu)*a*omega*c))
        return vx, vy, -f1*dx1-f2*dx2+p.force, -f1*dy1-f2*dy2, power
    return rhs


def integrate_trajectory(radius, periods, p=PARAMETERS):
    """Launch one osculating circular, prograde orbit from (radius,0).

    Circular refers to the DSB monopole; the nonaxisymmetric binary and F
    immediately perturb it. Solver internal steps retain close encounters;
    no uniform-time sampling can hide the rapid scattering episode.
    """
    if not np.isfinite(radius) or not 0 < radius < p.outer_stop_radius*p.separation:
        raise ValueError('initial radius must be positive and inside outer_stop_radius')
    if not np.isfinite(periods) or periods <= 0:
        raise ValueError('periods must be finite and positive')
    initial = [radius, 0, 0, math.sqrt(p.gm/radius), 0]

    def close_primary(t, state):
        r1, _, _, _ = binary_state(t, p)
        return np.linalg.norm(state[:2]-r1)-p.encounter_stop_radius*p.separation

    def close_secondary(t, state):
        _, r2, _, _ = binary_state(t, p)
        return np.linalg.norm(state[:2]-r2)-p.encounter_stop_radius*p.separation

    def outer_cutoff(t, state):
        return p.outer_stop_radius*p.separation-math.hypot(state[0], state[1])

    events = [close_primary, close_secondary, outer_cutoff]
    for event in events:
        event.terminal, event.direction = True, -1
        if event(0, np.asarray(initial)) <= 0:
            raise ValueError('initial state lies inside a stopping surface')
    sol = solve_ivp(make_rhs(p), (0, periods*p.period), initial, method='DOP853',
                    rtol=p.rtol, atol=p.atol, max_step=p.max_step_periods*p.period, events=events)
    if not sol.success:
        raise RuntimeError(sol.message)
    t, state = sol.t, sol.y.T
    x, y, vx, vy, work = state.T
    r = np.hypot(x, y)
    h = x*vy-y*vx
    e = np.hypot(vy*h/p.gm-x/r, -vx*h/p.gm-y/r)
    energy = (vx*vx+vy*vy)/2-p.gm/r
    with np.errstate(divide='ignore'):
        a_p = -p.gm/(2*energy)
    q = h*h/(p.gm*(1+e))  # periapsis formula valid for all conics
    r1, r2, _, _ = binary_state(t, p)
    d1, d2 = np.linalg.norm(state[:, :2]-r1, axis=1), np.linalg.norm(state[:, :2]-r2, axis=1)
    H = (vx*vx+vy*vy)/2-p.gm*(1-p.mu2)/d1-p.gm*p.mu2/d2-p.force*x
    balance = H-H[0]-work
    stop = next((name for name, times in zip(('primary cutoff', 'secondary cutoff', 'outer cutoff'), sol.t_events)
                 if len(times)), 'completed')
    metrics = {'initial_radius': radius, 'r0_over_r_kappa': radius/p.r_kappa,
               'periods_completed': t[-1]/p.period, 'e_max': float(e.max()), 'e_final': float(e[-1]),
               'r_min': float(r.min()), 'r_max': float(r.max()),
               'secondary_distance_min': float(d2.min()), 'primary_distance_min': float(d1.min()),
               'entered_chaotic_zone': bool(np.any(r < p.r_c)),
               'periapsis_crossed_chaotic_edge': bool(np.any(q < p.r_c)),
               'became_two_body_unbound': bool(np.any(energy > 0)),
               'relative_work_balance_error': float(abs(balance).max()/abs(H[0])),
               'stop': stop, 'rhs_evaluations': sol.nfev}
    return {'t': t, 'state': state, 'e': e, 'a_p': a_p, 'q': q, 'r': r,
            'energy': energy, 'work_balance': balance, 'metrics': metrics, 'parameters': asdict(p)}


def plot_trajectory(results, output_path):
    """Full inertial trajectories and central zooms showing binary encounters."""
    fig, axes = plt.subplots(2, len(results), figsize=(5*len(results), 9), squeeze=False, layout='constrained')
    for column, (name, result) in enumerate(results.items()):
        p = Parameters(**result['parameters'])
        xy = result['state'][:, :2]/p.separation
        for row, ax in enumerate(axes[:, column]):
            ax.plot(xy[:, 0], xy[:, 1], lw=0.3, alpha=0.5, color='#3478bd')
            for radius, label, color in ((p.r_c/p.separation, r'$r_c$', '#c83e4d'),
                                         (p.r_kappa/p.separation, r'$r_\kappa$', '#159b8e')):
                if np.isfinite(radius):
                    ax.add_patch(plt.Circle((0, 0), radius, fill=False, ls='--', color=color, lw=1, label=label))
            r1, r2, _, _ = binary_state(0, p)
            ax.scatter(*r1/p.separation, color='black', s=20)
            ax.scatter(*r2/p.separation, color='black', s=8)
            ax.scatter(*xy[0], color='#159b8e', s=22, zorder=5, label='start')
            ax.scatter(*xy[-1], color='#c83e4d', marker='x', s=25, zorder=5, label='end')
            kappa_limit = p.r_kappa/p.separation*1.1 if np.isfinite(p.r_kappa) else 0
            limit = max(abs(xy).max()*1.05, kappa_limit) if row == 0 else 2*p.r_c/p.separation
            ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal', xlabel='x/a', ylabel='y/a',
                   title=f'{name}: '+('full trajectory' if row == 0 else 'binary-region zoom'))
            ax.annotate('F (+x)', xy=(0.3, 0.93), xytext=(0.05, 0.93), xycoords='axes fraction',
                        arrowprops={'arrowstyle': '->'}, va='center', fontsize=8)
            ax.grid(alpha=0.15)
        axes[0, column].legend(fontsize=8, loc='lower right')
    fig.suptitle('Full binary gravity + constant conservative force; primary markers at t=0')
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_eccentricity(results, output_path):
    """Eccentricity histories and geometric evidence of chaotic-zone entry."""
    fig, axes = plt.subplots(2, len(results), figsize=(5*len(results), 8), squeeze=False, layout='constrained')
    for column, (name, result) in enumerate(results.items()):
        p = Parameters(**result['parameters'])
        time = result['t']/p.period
        ax, bx = axes[:, column]
        ax.plot(time, result['e'], color='#3478bd', lw=0.8)
        ax.axhline(1, color='#555555', lw=0.8, ls=':', label='two-body e=1')
        ax.set(ylim=(0, max(0.15, result['e'].max()*1.05)), ylabel='Osculating eccentricity', title=name)
        if result['e'].max() > 10:
            ax.set_yscale('symlog', linthresh=1)
        bx.plot(time, result['r']/p.separation, lw=0.6, color='#3478bd', label='actual r/a')
        bx.plot(time, result['q']/p.separation, lw=0.6, color='#b77925', label='osculating q/a')
        bx.axhline(p.r_c/p.separation, color='#c83e4d', ls='--', label=r'$r_c/a$')
        bx.set(yscale='log', xlabel='Time / binary period', ylabel='Distance / a')
        bx.legend(fontsize=8)
        for axis in (ax, bx):
            axis.xaxis.set_major_locator(MaxNLocator(5))
            axis.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
            axis.grid(alpha=0.15)
    fig.suptitle('Eccentricity pumping and periapsis evolution; crossing a nominal edge alone is not proof of chaos')
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--case', choices=[case[0] for case in CASES], nargs='+', help='Run selected cases')
    parser.add_argument('--periods', type=float, help='Override duration for all selected cases (e.g. a short check)')
    args = parser.parse_args(argv)
    p = PARAMETERS
    if p.force <= 0:
        raise ValueError('the r_kappa-based demonstration launches require force>0')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f'epsilon={p.epsilon:g}; r_kappa={p.r_kappa:.8g}; nominal r_c={p.r_c:.8g}', flush=True)
    results = {}
    for name, factor, periods in CASES:
        if args.case and name not in args.case:
            continue
        print(f'Integrating {name} from r0={factor*p.r_kappa:.8g} ...', flush=True)
        result = integrate_trajectory(factor*p.r_kappa, periods if args.periods is None else args.periods, p)
        results[name] = result
        np.savez_compressed(args.output_dir/(name+'.npz'), **{key: value for key, value in result.items()
                                                           if isinstance(value, np.ndarray)})
        print(json.dumps(result['metrics'], indent=2), flush=True)
    summary = {'parameters': asdict(p), 'r_kappa': p.r_kappa, 'r_c': p.r_c,
               'cases': {name: result['metrics'] for name, result in results.items()}}
    (args.output_dir/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    plot_trajectory(results, args.output_dir/'trajectories.png')
    plot_eccentricity(results, args.output_dir/'eccentricity.png')
    print(f'Saved results to {args.output_dir.resolve()}', flush=True)


if __name__ == '__main__':
    main()
