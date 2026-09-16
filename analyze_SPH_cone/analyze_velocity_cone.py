#!/usr/bin/env python3
"""Infer the velocity cone and bin particles by transverse speed."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats


HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE.parents[3] / "SPH" / "data_high_shifted.txt"


def load_particles(path: Path) -> dict[str, np.ndarray]:
	"""Load ID, velocity, and mass from the nine-column SPH table."""
	data = np.loadtxt(path, usecols=(0, 4, 5, 6, 7))
	if data.ndim != 2 or data.shape[1] != 5:
		raise ValueError(f"Could not read ID, velocity, and mass columns from {path}")
	valid = (
		np.isfinite(data).all(axis=1)
		& (data[:, 4] > 0.0)
		& (np.linalg.norm(data[:, 1:4], axis=1) > 0.0)
	)
	data = data[valid]
	return {"particle_id": data[:, 0].astype(np.int64), "velocity": data[:, 1:4], "mass": data[:, 4]}


def momentum_axis(velocity: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Return total momentum and its unit-vector direction."""
	momentum = np.sum(mass[:, None] * velocity, axis=0)
	magnitude = np.linalg.norm(momentum)
	if not np.isfinite(magnitude) or magnitude == 0.0:
		raise ValueError("Total particle momentum does not define a cone axis")
	return momentum, momentum / magnitude


def velocity_angles(velocity: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Return cos(theta) and theta [rad] between every velocity and the axis."""
	speed = np.linalg.norm(velocity, axis=1)
	cos_theta = np.clip((velocity @ axis) / speed, -1.0, 1.0)
	return cos_theta, np.arccos(cos_theta)


def cone_generators(velocity: np.ndarray, axis: np.ndarray, half_angle: float) -> np.ndarray:
	"""Construct the closest local generator on one circular cone per velocity."""
	axial = (velocity @ axis)[:, None] * axis
	transverse = velocity - axial
	transverse_norm = np.linalg.norm(transverse, axis=1)

	# Axis-aligned velocities have no azimuth; assign any stable normal direction.
	reference = np.array([1.0, 0.0, 0.0])
	if abs(reference @ axis) > 0.9:
		reference = np.array([0.0, 1.0, 0.0])
	fallback = reference - (reference @ axis) * axis
	fallback /= np.linalg.norm(fallback)

	radial = np.empty_like(velocity)
	nonzero = transverse_norm > np.finfo(float).eps
	radial[nonzero] = transverse[nonzero] / transverse_norm[nonzero, None]
	radial[~nonzero] = fallback
	radial_sign = np.where(np.einsum("ij,ij->i", velocity, radial) >= 0.0, 1.0, -1.0)
	return np.cos(half_angle) * axis + np.sin(half_angle) * radial_sign[:, None] * radial


def decompose_velocity(velocity: np.ndarray, generator: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Return signed generator-parallel speed and perpendicular-speed magnitude."""
	parallel = np.einsum("ij,ij->i", velocity, generator)
	perpendicular = np.linalg.norm(velocity - parallel[:, None] * generator, axis=1)
	return parallel, perpendicular


def quantile_velocity_bins(v_perp: np.ndarray, count: int = 5) -> dict[str, np.ndarray]:
	"""Assign nearly equal particle counts to global quantile-based speed bins."""
	if count < 2:
		raise ValueError("At least two v_perp bins are required")
	edges = np.quantile(v_perp, np.linspace(0.0, 1.0, count + 1))
	if np.any(np.diff(edges) <= 0.0):
		raise ValueError("Repeated quantiles prevent creation of distinct v_perp bins")
	index = np.searchsorted(edges[1:-1], v_perp, side="right")
	medians = np.array([np.median(v_perp[index == k]) for k in range(count)])
	counts = np.bincount(index, minlength=count)
	return {"bin_index": index.astype(np.int16), "bin_edges": edges, "bin_medians": medians, "bin_counts": counts}


def save_velocity_bins(
	output_dir: Path, particle_id: np.ndarray, v_perp: np.ndarray, bins: dict[str, np.ndarray]
) -> tuple[Path, Path]:
	"""Save the large ID mapping compactly and a small human-readable summary."""
	npz_path = output_dir / f"vperp_bins_{len(bins['bin_counts'])}.npz"
	np.savez_compressed(
		npz_path,
		particle_id=particle_id,
		v_perp=v_perp,
		bin_index=bins["bin_index"],
		bin_edges=bins["bin_edges"],
		bin_medians=bins["bin_medians"],
	)
	csv_path = output_dir / f"vperp_bins_{len(bins['bin_counts'])}_summary.csv"
	with csv_path.open("w", newline="") as handle:
		writer = csv.writer(handle)
		writer.writerow(("bin_index", "lower_cm_s", "upper_cm_s", "median_cm_s", "particle_count"))
		for k, (low, high, median, count) in enumerate(
			zip(bins["bin_edges"][:-1], bins["bin_edges"][1:], bins["bin_medians"], bins["bin_counts"])
		):
			writer.writerow((k, low, high, median, count))
	return npz_path, csv_path


def normality_metrics(values: np.ndarray, max_points: int = 100_000) -> dict[str, float]:
	"""Describe normality using full-data moments and sampled normal Q-Q correlation."""
	values = np.asarray(values)[np.isfinite(values)]
	qq_values = values[np.linspace(0, len(values) - 1, max_points, dtype=int)] if len(values) > max_points else values
	_, (_, _, qq_r) = stats.probplot(qq_values, dist="norm")
	return {
		"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
		"median": float(np.median(values)), "skewness": float(stats.skew(values, bias=False)),
		"excess_kurtosis": float(stats.kurtosis(values, fisher=True, bias=False)),
		"normal_qq_r2": float(qq_r**2),
	}


def plot_distributions(
	cos_theta: np.ndarray, theta_deg: np.ndarray, parallel: np.ndarray,
	perpendicular: np.ndarray, output_dir: Path, bins: int, dpi: int,
) -> None:
	"""Save angle-normality and velocity-component distribution figures."""
	fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
	for ax, values, label, color in (
		(axes[0], cos_theta, r"$\cos\theta$", "#276FBF"),
		(axes[1], theta_deg, r"$\theta$ [deg]", "#D1495B"),
	):
		metrics = normality_metrics(values)
		ax.hist(values, bins=bins, density=True, color=color, alpha=0.65)
		x = np.linspace(values.min(), values.max(), 500)
		ax.plot(x, stats.norm.pdf(x, metrics["mean"], metrics["std"]), color="#202020", lw=2, label="Normal fit")
		ax.axvline(metrics["mean"], color="#202020", ls="--", label="Mean")
		ax.text(0.03, 0.96, f"skew = {metrics['skewness']:.3f}\nexcess kurtosis = {metrics['excess_kurtosis']:.3f}\nQ-Q $R^2$ = {metrics['normal_qq_r2']:.5f}", transform=ax.transAxes, va="top")
		ax.set(xlabel=label, ylabel="Probability density")
		ax.legend(frameon=False)
		ax.grid(alpha=0.18)
	fig.savefig(output_dir / "velocity_angle_distributions.png", dpi=dpi, bbox_inches="tight")
	plt.close(fig)

	fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
	for ax, values, label, color in (
		(axes[0], parallel, r"$v_{\parallel}$ [cm s$^{-1}$]", "#2A9D8F"),
		(axes[1], perpendicular, r"$v_{\perp}$ [cm s$^{-1}$]", "#E76F51"),
	):
		low, high = np.percentile(values, (0.1, 99.9))
		displayed = values[(values >= low) & (values <= high)]
		ax.hist(displayed, bins=bins, range=(low, high), color=color, alpha=0.75)
		ax.axvline(np.median(values), color="#202020", ls=":", label=f"Median = {np.median(values):.3g}")
		ax.text(0.97, 0.96, f"Full-data mean = {np.mean(values):.3g}\nDisplayed: 0.1–99.9 percentile", transform=ax.transAxes, ha="right", va="top")
		ax.set(xlabel=label, ylabel="Particle count", yscale="log")
		ax.legend(frameon=False)
		ax.grid(alpha=0.18)
	fig.savefig(output_dir / "velocity_component_distributions.png", dpi=dpi, bbox_inches="tight")
	plt.close(fig)


def analyze(input_path: Path, output_dir: Path, bin_count: int = 5, plot_bins: int = 100, dpi: int = 300) -> dict:
	"""Run the cone analysis and save distributions, bin mapping, and metadata."""
	output_dir.mkdir(parents=True, exist_ok=True)
	particles = load_particles(input_path)
	momentum, axis = momentum_axis(particles["velocity"], particles["mass"])
	cos_theta, theta = velocity_angles(particles["velocity"], axis)
	half_angle = float(np.mean(theta))
	generators = cone_generators(particles["velocity"], axis, half_angle)
	parallel, perpendicular = decompose_velocity(particles["velocity"], generators)
	v_bins = quantile_velocity_bins(perpendicular, bin_count)
	npz_path, csv_path = save_velocity_bins(output_dir, particles["particle_id"], perpendicular, v_bins)
	plot_distributions(cos_theta, np.degrees(theta), parallel, perpendicular, output_dir, plot_bins, dpi)

	cos_metrics = normality_metrics(cos_theta)
	theta_metrics = normality_metrics(np.degrees(theta))
	summary = {
		"input_file": str(input_path.resolve()), "particle_count": int(len(theta)),
		"total_momentum_g_cm_per_s": momentum.tolist(), "cone_axis_unit_vector": axis.tolist(),
		"half_open_angle_deg": float(np.degrees(half_angle)),
		"normality_comparison": {
			"preferred_by_qq_r2": "cos_theta" if cos_metrics["normal_qq_r2"] > theta_metrics["normal_qq_r2"] else "theta_deg",
			"cos_theta": cos_metrics, "theta_deg": theta_metrics,
		},
		"velocity_components_cm_per_s": {"parallel": normality_metrics(parallel), "perpendicular_magnitude": normality_metrics(perpendicular)},
		"v_perp_bins": {"count": bin_count, "edges_cm_s": v_bins["bin_edges"].tolist(), "medians_cm_s": v_bins["bin_medians"].tolist(), "particle_counts": v_bins["bin_counts"].tolist(), "mapping_file": str(npz_path), "summary_file": str(csv_path)},
	}
	(output_dir / "velocity_cone_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
	return summary


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
	parser.add_argument("--output-dir", type=Path, default=HERE / "velocity_cone_analysis")
	parser.add_argument("--vperp-bins", type=int, default=5)
	parser.add_argument("--plot-bins", type=int, default=100)
	parser.add_argument("--dpi", type=int, default=300)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	summary = analyze(args.input, args.output_dir, args.vperp_bins, args.plot_bins, args.dpi)
	print(f"Particles analyzed: {summary['particle_count']:,}")
	print(f"Cone axis: {np.asarray(summary['cone_axis_unit_vector'])}")
	print(f"Mean half-opening angle: {summary['half_open_angle_deg']:.6f} deg")
	print(f"v_perp mapping: {summary['v_perp_bins']['mapping_file']}")


if __name__ == "__main__":
	main()
