#!/usr/bin/env python3
"""Analyze particle velocities relative to an inferred ejecta-cone surface."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def load_particles(path: Path) -> dict[str, np.ndarray]:
    """Load velocity and mass from the nine-column table, discarding invalid rows."""
    data = np.loadtxt(path, usecols=(4, 5, 6, 7))
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"Could not read velocity and mass columns from {path}")

    particles = dict(zip(("vx", "vy", "vz", "mass"), data.T))
    valid = (
        np.isfinite(data).all(axis=1)
        & (particles["mass"] > 0.0)
        & (np.linalg.norm(data[:, :3], axis=1) > 0.0)
    )
    return {name: values[valid] for name, values in particles.items()}


def momentum_axis(velocity: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return total momentum and its unit vector."""
    momentum = np.sum(mass[:, None] * velocity, axis=0)
    magnitude = np.linalg.norm(momentum)
    if not np.isfinite(magnitude) or magnitude == 0.0:
        raise ValueError("The total particle momentum does not define a cone axis")
    return momentum, momentum / magnitude


def velocity_angles(velocity: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return cos(theta) and theta [rad] between each velocity and the axis."""
    speed = np.linalg.norm(velocity, axis=1)
    cos_theta = np.clip((velocity @ axis) / speed, -1.0, 1.0)
    return cos_theta, np.arccos(cos_theta)


def cone_generators(
    velocity: np.ndarray, axis: np.ndarray, half_angle: float
) -> np.ndarray:
    """Construct the closest cone-surface generator for every velocity.

    Each velocity and the cone axis define a meridional plane. The two possible
    slant directions in that plane use opposite transverse directions; the one
    having the larger dot product with the velocity is retained.
    """
    axial = (velocity @ axis)[:, None] * axis
    transverse = velocity - axial
    transverse_norm = np.linalg.norm(transverse, axis=1)

    # Velocities exactly on the axis have no azimuth; assign a stable arbitrary
    # transverse direction so the surface generator remains well defined.
    reference = np.array([1.0, 0.0, 0.0])
    if abs(reference @ axis) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    fallback = reference - (reference @ axis) * axis
    fallback /= np.linalg.norm(fallback)

    radial = np.empty_like(velocity)
    nonzero = transverse_norm > np.finfo(float).eps
    radial[nonzero] = transverse[nonzero] / transverse_norm[nonzero, None]
    radial[~nonzero] = fallback

    # Choosing between the mirrored generators is equivalent to choosing the
    # sign of the radial term that maximizes its dot product with velocity.
    radial_sign = np.where(np.einsum("ij,ij->i", velocity, radial) >= 0.0, 1.0, -1.0)
    return np.cos(half_angle) * axis + np.sin(half_angle) * radial_sign[:, None] * radial


def decompose_velocity(
    velocity: np.ndarray, generator: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return signed parallel speed and perpendicular-speed magnitude [cm/s]."""
    parallel = np.einsum("ij,ij->i", velocity, generator)
    residual = velocity - parallel[:, None] * generator
    perpendicular = np.linalg.norm(residual, axis=1)
    return parallel, perpendicular


def normality_metrics(values: np.ndarray, max_points: int = 100_000) -> dict[str, float]:
    """Describe normality using moments and normal Q-Q correlation."""
    finite = np.asarray(values)[np.isfinite(values)]
    qq_values = finite
    if finite.size > max_points:
        indices = np.linspace(0, finite.size - 1, max_points, dtype=int)
        qq_values = finite[indices]
    _, (_, _, qq_r) = stats.probplot(qq_values, dist="norm")
    return {
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite, ddof=1)),
        "median": float(np.median(finite)),
        "skewness": float(stats.skew(finite, bias=False)),
        "excess_kurtosis": float(stats.kurtosis(finite, fisher=True, bias=False)),
        "normal_qq_r2": float(qq_r**2),
    }


def plot_normal_comparison(
    cos_theta: np.ndarray, theta_deg: np.ndarray, output: Path, bins: int, dpi: int
) -> None:
    """Plot angle distributions with fitted normal probability densities."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, values, label, color in (
        (axes[0], cos_theta, r"$\cos\theta$", "#276FBF"),
        (axes[1], theta_deg, r"$\theta$ [deg]", "#D1495B"),
    ):
        metrics = normality_metrics(values)
        ax.hist(values, bins=bins, density=True, color=color, alpha=0.65, edgecolor="none")
        x = np.linspace(np.min(values), np.max(values), 500)
        ax.plot(x, stats.norm.pdf(x, metrics["mean"], metrics["std"]), color="#202020", lw=2,
                label="Normal fit")
        ax.axvline(metrics["mean"], color="#202020", ls="--", lw=1.3, label="Mean")
        ax.text(0.03, 0.96,
                f"skew = {metrics['skewness']:.3f}\n"
                f"excess kurtosis = {metrics['excess_kurtosis']:.3f}\n"
                f"Q-Q $R^2$ = {metrics['normal_qq_r2']:.5f}",
                transform=ax.transAxes, va="top", fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"})
        ax.set(xlabel=label, ylabel="Probability density")
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_velocity_components(
    parallel: np.ndarray, perpendicular: np.ndarray, output: Path, bins: int, dpi: int
) -> None:
    """Plot parallel and perpendicular velocity-component distributions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for ax, values, label, color in (
        (axes[0], parallel, r"$v_{\parallel}$ [cm s$^{-1}$]", "#2A9D8F"),
        (axes[1], perpendicular, r"$v_{\perp}$ [cm s$^{-1}$]", "#E76F51"),
    ):
        low, high = np.percentile(values, (0.1, 99.9))
        displayed = values[(values >= low) & (values <= high)]
        ax.hist(displayed, bins=bins, range=(low, high), color=color, alpha=0.75,
                edgecolor="none")
        ax.axvline(np.median(values), color="#202020", ls=":", lw=1.5,
                   label=f"Median = {np.median(values):.3g}")
        ax.text(0.97, 0.96, f"Full-data mean = {np.mean(values):.3g}\n"
                "Displayed: 0.1–99.9 percentile",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.82, "edgecolor": "none"})
        ax.set(xlabel=label, ylabel="Particle count")
        ax.set_yscale("log")
        ax.legend(frameon=False)
        ax.grid(alpha=0.18)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def analyze(input_path: Path, output_dir: Path, bins: int = 100, dpi: int = 300) -> dict:
    """Run the cone analysis, save plots and a JSON numerical summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    particles = load_particles(input_path)
    velocity = np.column_stack((particles["vx"], particles["vy"], particles["vz"]))
    momentum, axis = momentum_axis(velocity, particles["mass"])
    cos_theta, theta = velocity_angles(velocity, axis)
    half_angle = float(np.mean(theta))
    generators = cone_generators(velocity, axis, half_angle)
    parallel, perpendicular = decompose_velocity(velocity, generators)
    theta_deg = np.degrees(theta)

    cos_metrics = normality_metrics(cos_theta)
    theta_metrics = normality_metrics(theta_deg)
    closer_to_normal = (
        "cos_theta" if cos_metrics["normal_qq_r2"] > theta_metrics["normal_qq_r2"] else "theta_deg"
    )
    summary = {
        "input_file": str(input_path.resolve()),
        "particle_count": int(len(theta)),
        "total_momentum_g_cm_per_s": momentum.tolist(),
        "cone_axis_unit_vector": axis.tolist(),
        "half_open_angle_deg": float(np.degrees(half_angle)),
        "normality_comparison": {
            "preferred_by_qq_r2": closer_to_normal,
            "cos_theta": cos_metrics,
            "theta_deg": theta_metrics,
        },
        "velocity_components_cm_per_s": {
            "parallel": normality_metrics(parallel),
            "perpendicular_magnitude": normality_metrics(perpendicular),
        },
    }

    plot_normal_comparison(cos_theta, theta_deg, output_dir / "velocity_angle_distributions.png", bins, dpi)
    plot_velocity_components(parallel, perpendicular, output_dir / "velocity_component_distributions.png", bins, dpi)
    (output_dir / "velocity_cone_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data_high_shifted.txt"),
                        help="Nine-column SPH particle table")
    parser.add_argument("--output-dir", type=Path, default=Path("velocity_cone_analysis"))
    parser.add_argument("--bins", type=int, default=100)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = analyze(args.input, args.output_dir, args.bins, args.dpi)
    print(f"Particles analyzed: {summary['particle_count']:,}")
    print(f"Cone axis: {np.asarray(summary['cone_axis_unit_vector'])}")
    print(f"Mean half-opening angle: {summary['half_open_angle_deg']:.6f} deg")
    print("Closer to normal by Q-Q R^2: "
          f"{summary['normality_comparison']['preferred_by_qq_r2']}")
    print(f"Outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
