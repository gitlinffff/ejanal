from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np

DEFAULT_PARTICLE_COUNT = 100000
DEFAULT_THETA_DEG = 65.0
DEFAULT_MU_MPS = 0.14       # mean speed
DEFAULT_SIGMA_MPS = 0.0133  # sigma
DEFAULT_RADIUS_MIN_M = 3.55648031e-04
DEFAULT_RADIUS_MAX_M = 5.96362332e-03
DEFAULT_DENSITY_GCC = 3.0
DEFAULT_POSITION_M = np.array([0.0, -100.0, 0.0], dtype=float)
DEFAULT_SRP_DIR = np.array(
    [7.619890838370746e-01, 6.304187821932250e-01, 1.481377574123046e-01],
    dtype=float,
)
DEFAULT_SEED = 0
DEFAULT_OUTPUT = Path("/Users/linfel/didymos/scix-ej/workspace/dust_uniform_radius.txt")
DEFAULT_PLOT_OUTPUT = Path("/Users/linfel/didymos/scix-ej/workspace/velocity_distribution.png")


def generate_ejecta_velocities(
    rng,
    n=DEFAULT_PARTICLE_COUNT,
    theta_deg=DEFAULT_THETA_DEG,
    mu=DEFAULT_MU_MPS,
    sigma=DEFAULT_SIGMA_MPS,
):
    """Generate cone-aligned initial velocities in m/s."""
    theta = np.radians(theta_deg)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    v_mag = rng.normal(mu, sigma, n)

    vx = v_mag * np.sin(theta) * np.cos(phi)
    vy = -v_mag * np.cos(theta)
    vz = v_mag * np.sin(theta) * np.sin(phi)
    return np.column_stack([vx, vy, vz])


def plot_velocity_density(V, output_path=DEFAULT_PLOT_OUTPUT, srp_dir=DEFAULT_SRP_DIR):
    """Decompose velocity into SRP-aligned components and save a 2D density plot."""
    n_hat = srp_dir / np.linalg.norm(srp_dir)
    v_para = np.dot(V, n_hat)
    v_perp = np.linalg.norm(V - np.outer(v_para, n_hat), axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6), dpi=100)
    lim = 0.5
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
    rng,
    velocities_mps,
    n=DEFAULT_PARTICLE_COUNT,
    radius_min_m=DEFAULT_RADIUS_MIN_M,
    radius_max_m=DEFAULT_RADIUS_MAX_M,
):
    """Build a 9-column dust file table in cgs units."""
    radii_m = rng.uniform(radius_min_m, radius_max_m, n)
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


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a dust file with cone velocities and uniformly distributed "
            "particle radii."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output path for the dust file. Default: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_PARTICLE_COUNT,
        help=f"Number of particles to generate. Default: {DEFAULT_PARTICLE_COUNT}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Seed for reproducible sampling. Default: {DEFAULT_SEED}",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a 2D velocity-density plot using the default SRP direction.",
    )
    parser.add_argument(
        "--plot-output",
        type=Path,
        default=DEFAULT_PLOT_OUTPUT,
        help=f"Output path for the velocity plot. Default: {DEFAULT_PLOT_OUTPUT}",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    velocities_mps = generate_ejecta_velocities(rng, n=args.count)
    if args.plot:
        plot_velocity_density(velocities_mps, output_path=args.plot_output)
    table = build_dust_table(rng, velocities_mps=velocities_mps, n=args.count)
    write_dust_file(args.output, table)
    print(args.output)


if __name__ == "__main__":
    main()
