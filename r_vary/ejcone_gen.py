from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np

import radius_config as radius_cfg
from dart_ejecta_direction import neg_DART_incident_Dimorlocal

DEFAULT_THETA_DEG = (60.0, 70.0)
DEFAULT_ESCAPE_SPEED_MPS = 0.14
DEFAULT_DENSITY_GCC = 3.0
DEFAULT_POSITION_M = np.array([0.0, -75.71, 0.0], dtype=float)
DEFAULT_CONE_AXIS = neg_DART_incident_Dimorlocal

DEFAULT_SRP_DIR = np.array(
    [7.619890838370746e-01, 6.304187821932250e-01, 1.481377574123046e-01],
    dtype=float,
)
#DEFAULT_SRP_DIR = np.array(
#    [0.0, 1.0, 0.0],
#    dtype=float,
#)
DEFAULT_SEED = 0
DEFAULT_OUTDIR = Path("/Users/linfel/didymos/conegen/test_conegen1")
DUST_OUTPUT = DEFAULT_OUTDIR / "dust_uniform_radius.txt"
DEFAULT_PLOT_OUTPUT = DEFAULT_OUTDIR / "velocity_distribution.png"
METADATA_OUTPUT = DEFAULT_OUTDIR / "metadata.txt"


def sample_cone_directions(
	rng,
	n,
	theta_deg=DEFAULT_THETA_DEG,
	axis=DEFAULT_CONE_AXIS,
):
	"""Sample unit vectors uniformly in solid angle around an arbitrary axis."""
	theta1_deg, theta2_deg = theta_deg
	if not 0.0 <= theta1_deg <= theta2_deg <= 180.0:
		raise ValueError(
			"Cone angles must satisfy 0 <= theta1 <= theta2 <= 180 degrees."
		)

	axis = np.asarray(axis, dtype=float)
	axis_norm = np.linalg.norm(axis)
	if axis_norm == 0.0:
		raise ValueError("Cone axis must be nonzero.")
	axis = axis / axis_norm

	# Choose a reference vector that is not parallel to the cone axis.
	if abs(axis[2]) < 0.9:
		reference = np.array([0.0, 0.0, 1.0])
	else:
		reference = np.array([1.0, 0.0, 0.0])

	# Construct two unit vectors perpendicular to the cone axis.
	basis1 = np.cross(reference, axis)
	basis1 /= np.linalg.norm(basis1)
	basis2 = np.cross(axis, basis1)

	theta1, theta2 = np.radians([theta1_deg, theta2_deg])
	cos_theta = rng.uniform(np.cos(theta2), np.cos(theta1), n)
	sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
	phi = rng.uniform(0.0, 2.0 * np.pi, n)

	return (
		cos_theta[:, None] * axis
		+ sin_theta[:, None]
		* (np.cos(phi)[:, None] * basis1 + np.sin(phi)[:, None] * basis2)
	)


def generate_ejecta_velocities_vsd(
    rng,
    radii_m,
    kappa,
    gamma,
    theta_deg=DEFAULT_THETA_DEG,
    escape_speed_mps=DEFAULT_ESCAPE_SPEED_MPS,
    cone_axis=DEFAULT_CONE_AXIS,
):
    """Generate cone-aligned velocities using the radius-dependent VSD."""
    radii_m = np.asarray(radii_m, dtype=float)
    if np.any(radii_m <= 0.0):
        raise ValueError("Particle radii must all be positive.")
    if kappa < 0.0:
        raise ValueError("kappa must be non-negative.")

    n = radii_m.size
    directions = sample_cone_directions(rng, n, theta_deg, axis=cone_axis)
    rho = rng.uniform(0.0, 1.0, n)
    v_radius = kappa * radii_m ** (-gamma)
    v_mag = escape_speed_mps + rho * v_radius
    return v_mag[:, None] * directions



def plot_velocity_density(V, output_path=DEFAULT_PLOT_OUTPUT, srp_dir=DEFAULT_SRP_DIR):
	"""Decompose velocity into SRP-aligned components and save a 2D density plot."""
	speed = np.linalg.norm(V, axis=1)
	n_hat = srp_dir / np.linalg.norm(srp_dir)
	v_para = np.dot(V, n_hat)
	v_perp = np.linalg.norm(V - np.outer(v_para, n_hat), axis=1)

	output_path.parent.mkdir(parents=True, exist_ok=True)

	plt.figure(figsize=(8, 6), dpi=100)
#	lim = 0.5
	lim = speed.max() * 1.05
	resolution = 0.001 # m/s per bin
	nx = int((2 * lim) / resolution); ny = int(lim / resolution)

	plt.hist2d(v_para, v_perp, bins=[nx,ny], range=[[-lim, lim], [0, lim]], cmap="turbo")
	plt.colorbar(label="Particle Count")
	plt.xlabel(r"$v_{parallel}$ (m/s)")
	plt.ylabel(r"$v_{perpendicular}$ (m/s)")
	plt.title("Ejecta Velocity Density (Relative to SRP Direction)")
	plt.gca().set_aspect('equal', adjustable='box')
	plt.grid(alpha=0.3)
	plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
	plt.close()


def build_dust_table(
    velocities_mps,
    radii_m,
):
    """Build a 9-column dust file table in cgs units."""
    radii_m = np.asarray(radii_m, dtype=float)
    n = len(radii_m)
    if velocities_mps.shape != (n, 3):
        raise ValueError("velocities_mps must have shape (len(radii_m), 3).")

    positions_m = np.repeat(DEFAULT_POSITION_M[None, :], n, axis=0)
    ids = np.arange(1, n + 1, dtype=float)

    positions_cm = positions_m * 100.0
    velocities_cms = velocities_mps * 100.0
    radii_cm = radii_m * 100.0
    density_gcc = np.full(n, DEFAULT_DENSITY_GCC, dtype=float)

    return np.column_stack(
        [
            ids,
            positions_cm,
            velocities_cms,
            radii_cm,
            density_gcc,
        ]
    )


def write_dust_file(output_path, table):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output_path, table, fmt="%.18e", delimiter=" ")


def write_metadata_file(output_path, *, count, theta_deg, cone_axis,
                        escape_speed_mps, radius_set_edges_m,
                        particles_per_radius_set, kappa, gamma):
    """Write the parameters needed to reproduce a dust realization."""
    position = ", ".join(map(str, DEFAULT_POSITION_M))
    cone_axis = np.asarray(cone_axis, dtype=float)
    cone_axis_norm = np.linalg.norm(cone_axis)
    if cone_axis_norm == 0.0:
        raise ValueError("Cone axis must be nonzero.")
    cone_axis = cone_axis / cone_axis_norm
    values = {
        "dust_count": count,
        "theta_deg": f"[{theta_deg[0]}, {theta_deg[1]}]",
        "cone_axis": np.array2string(cone_axis, separator=", "),
        "escape_speed_mps": escape_speed_mps,
        "radius_set_edges_m": np.array2string(radius_set_edges_m, separator=", "),
        "particles_per_radius_set": particles_per_radius_set,
        "dust_density_g_cm3": DEFAULT_DENSITY_GCC,
        "dust_position_m": f"[{position}]",
        "kappa": kappa,
        "gamma": gamma,
    }
    output_path.write_text(
        "".join(f"{key}: {value}\n" for key, value in values.items()),
        encoding="utf-8",
    )


def generate_dust_data(
    outdir,
    *,
    particles_per_radius_set=radius_cfg.PARTICLES_PER_RADIUS_SET,
    num_radius_sets=radius_cfg.NUM_RADIUS_SETS,
    seed=DEFAULT_SEED,
    kappa=None,
    gamma=None,
    theta_deg=DEFAULT_THETA_DEG,
    cone_axis=DEFAULT_CONE_AXIS,
    escape_speed_mps=DEFAULT_ESCAPE_SPEED_MPS,
    radius_min_m=radius_cfg.RADIUS_MIN_M,
    radius_max_m=radius_cfg.RADIUS_MAX_M,
    plot=True,
):
    """Generate dust data, metadata, and optionally a velocity plot."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    if kappa is None or gamma is None:
        raise ValueError("kappa and gamma are required")
    radius_set_edges_m = radius_cfg.radius_set_edges_m(
        radius_min_m, radius_max_m, num_radius_sets
    )
    radii_m = np.concatenate([
        rng.uniform(lower, upper, particles_per_radius_set)
        for lower, upper in zip(radius_set_edges_m[:-1], radius_set_edges_m[1:])
    ])
    velocities_mps = generate_ejecta_velocities_vsd(
        rng, radii_m, kappa, gamma, theta_deg, escape_speed_mps, cone_axis
    )
    count = radii_m.size

    dust_output = outdir / DUST_OUTPUT.name
    write_dust_file(
        dust_output,
        build_dust_table(velocities_mps=velocities_mps, radii_m=radii_m),
    )
    write_metadata_file(
        outdir / METADATA_OUTPUT.name,
        count=count,
        theta_deg=theta_deg,
        cone_axis=cone_axis,
        escape_speed_mps=escape_speed_mps,
        radius_set_edges_m=radius_set_edges_m,
        particles_per_radius_set=particles_per_radius_set,
        kappa=kappa,
        gamma=gamma,
    )
    if plot:
        plot_velocity_density(velocities_mps, outdir / DEFAULT_PLOT_OUTPUT.name)
    return dust_output


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate VSD cone ejecta with uniform radii inside logarithmic radius sets."
        )
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help=f"Directory for generated files. Default: {DEFAULT_OUTDIR}",
    )
    parser.add_argument(
        "--particles-per-radius-set",
        type=int,
        default=radius_cfg.PARTICLES_PER_RADIUS_SET,
        help="Number of particles sampled in each radius set.",
    )
    parser.add_argument(
        "--num-radius-sets",
        type=int,
        default=radius_cfg.NUM_RADIUS_SETS,
        help="Number of logarithmic radius sets.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for reproducible sampling. Default: {DEFAULT_SEED}",
    )
    parser.add_argument(
        "--kappa",
        type=float,
        help="VSD coefficient in v_radius = kappa * radius**(-gamma).",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        help="VSD exponent in v_radius = kappa * radius**(-gamma).",
    )
    parser.add_argument(
        "--escape-speed",
        type=float,
        default=DEFAULT_ESCAPE_SPEED_MPS,
        help=f"Escape speed in m/s used by the VSD method. Default: {DEFAULT_ESCAPE_SPEED_MPS}",
    )
    parser.add_argument(
        "--theta1",
        type=float,
        default=DEFAULT_THETA_DEG[0],
        help=f"Inner cone half-angle in degrees. Default: {DEFAULT_THETA_DEG[0]}",
    )
    parser.add_argument(
        "--theta2",
        type=float,
        default=DEFAULT_THETA_DEG[1],
        help=f"Outer cone half-angle in degrees. Default: {DEFAULT_THETA_DEG[1]}",
    )
    parser.add_argument(
        "--plot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save a 2D velocity-density plot using the default SRP direction.",
    )
    args = parser.parse_args()
    if args.particles_per_radius_set <= 0:
        parser.error("--particles-per-radius-set must be positive")
    if args.num_radius_sets <= 0:
        parser.error("--num-radius-sets must be positive")
    if args.kappa is None or args.gamma is None:
        parser.error("--kappa and --gamma are required")
    if args.kappa is not None and args.kappa < 0.0:
        parser.error("--kappa must be non-negative")
    if args.escape_speed < 0.0:
        parser.error("--escape-speed must be non-negative")
    if not 0.0 <= args.theta1 <= args.theta2 <= 180.0:
        parser.error("cone angles must satisfy 0 <= theta1 <= theta2 <= 180")
    return args


def main():
    args = parse_args()
    dust_output = generate_dust_data(
        args.outdir,
        particles_per_radius_set=args.particles_per_radius_set,
        num_radius_sets=args.num_radius_sets,
        seed=args.seed,
        kappa=args.kappa,
        gamma=args.gamma,
        theta_deg=(args.theta1, args.theta2),
        escape_speed_mps=args.escape_speed,
        plot=args.plot,
    )
    print(dust_output)


if __name__ == "__main__":
    main()
"""
python ejcone_gen.py \
  --particles-per-radius-set 100000 \
  --kappa 0.09953 \
  --gamma 0.4 \
	--outdir /Users/linfel/didymos/conegen/cone_100000_id02
"""
