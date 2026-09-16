#!/usr/bin/env python3
"""Fit transverse-velocity weighting to a tail-aligned HST profile."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import curve_fit, least_squares

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EJANAL = HERE.parent
ROOT = EJANAL.parents[2]
sys.path.insert(0, str(EJANAL / "hst_imageprocess"))
import fit_image_regularize_summary as image_fit


def read_json(path: Path) -> dict:
	return json.loads(path.read_text())


def read_background(path: Path) -> tuple[float, float]:
	"""Read the robust method-1 background and noise values."""
	with path.open(newline="") as handle:
		for row in csv.DictReader(handle):
			if row["method"] == "method1_iterative_robust_median_mad":
				return float(row["background_level"]), float(row["noise_std"])
	raise ValueError(f"Method-1 background row not found in {path}")


def load_velocity_bins(path: Path) -> dict[str, np.ndarray]:
	"""Load and ID-sort the global initial-velocity bin assignment."""
	with np.load(path) as data:
		result = {name: data[name] for name in data.files}
	order = np.argsort(result["particle_id"])
	result["particle_id"] = result["particle_id"][order]
	result["bin_index"] = result["bin_index"][order]
	result["v_perp"] = result["v_perp"][order]
	return result


def map_particle_bins(particle_id: np.ndarray, velocity_bins: dict) -> tuple[np.ndarray, np.ndarray]:
	"""Map snapshot particle IDs to their initial v_perp bins."""
	reference_id = velocity_bins["particle_id"]
	position = np.searchsorted(reference_id, particle_id)
	matched = position < len(reference_id)
	matched[matched] &= reference_id[position[matched]] == particle_id[matched]
	bin_index = np.full(len(particle_id), -1, dtype=np.int16)
	bin_index[matched] = velocity_bins["bin_index"][position[matched]]
	return bin_index, matched


def gaussian_profile(y: np.ndarray, amplitude: float, center: float, sigma: float) -> np.ndarray:
	return amplitude * np.exp(-0.5 * ((y - center) / sigma) ** 2)


def fit_gaussian_profile(y: np.ndarray, profile: np.ndarray) -> dict[str, float]:
	"""Fit background-subtracted peak, center, and Gaussian sigma."""
	valid = np.isfinite(y) & np.isfinite(profile)
	y_fit, intensity = y[valid], profile[valid]
	if len(y_fit) < 4 or np.max(intensity) <= 0.0:
		raise ValueError("Transverse profile has insufficient positive finite data")
	center0 = y_fit[np.argmax(intensity)]
	positive = np.clip(intensity, 0.0, None)
	sigma0 = np.sqrt(np.sum(positive * (y_fit - center0) ** 2) / max(np.sum(positive), np.finfo(float).tiny))
	parameters, covariance = curve_fit(
		gaussian_profile, y_fit, intensity,
		p0=(np.max(intensity), center0, max(sigma0, 1.0)),
		bounds=((0.0, y_fit.min(), 0.1), (np.inf, y_fit.max(), np.ptp(y_fit))),
		maxfev=20_000,
	)
	return {
		"amplitude": float(parameters[0]), "center_px": float(parameters[1]),
		"sigma_px": float(parameters[2]), "fwhm_px": float(2.0 * np.sqrt(2.0 * np.log(2.0)) * parameters[2]),
		"covariance": covariance.tolist(),
	}


def tail_sampling_grid(
	metadata: dict, start_fraction: float | None, end_fraction: float,
	transverse_half_width_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
	"""Build a one-pixel grid aligned with the metadata tail direction."""
	tail_length = float(metadata["tail_length_px"])
	start_fraction = float(metadata["nucleus_radius_px"]) / tail_length if start_fraction is None else start_fraction
	if not 0.0 <= start_fraction < end_fraction <= 1.0:
		raise ValueError("Tail fractions must satisfy 0 <= start < end <= 1")
	along = np.arange(start_fraction * tail_length, end_fraction * tail_length + 0.5, 1.0)
	half_width = transverse_half_width_factor * float(metadata["tail_half_width_px"])
	across = np.arange(-half_width, half_width + 0.5, 1.0)
	angle = np.radians(float(metadata["tail_angle_deg"]))
	perp_grid, along_grid = np.meshgrid(across, along, indexing="ij")
	y = metadata["nucleus_y"] + along_grid * np.sin(angle) - perp_grid * np.cos(angle)
	x = metadata["nucleus_x"] + along_grid * np.cos(angle) + perp_grid * np.sin(angle)
	return along, across, y, x, start_fraction


def resample_tail(image: np.ndarray, y: np.ndarray, x: np.ndarray, outside: float) -> np.ndarray:
	"""Resample a 2D image onto the common tail-aligned one-pixel grid."""
	return map_coordinates(np.asarray(image, dtype=float), (y, x), order=1, mode="constant", cval=outside)


def apply_psf(image: np.ndarray, enabled: bool, sigma_px: float) -> np.ndarray:
	"""Optionally convolve an image or image stack with a flux-preserving Gaussian PSF."""
	if not enabled:
		return image
	if sigma_px <= 0.0:
		raise ValueError("PSF sigma must be positive")
	sigma = (sigma_px, sigma_px) + ((0.0,) if image.ndim == 3 else ())
	return gaussian_filter(image, sigma=sigma, mode="constant", cval=0.0)


def bootstrap_hst_profile(
	rectangle: np.ndarray, across: np.ndarray, samples: int, block_length: int, seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Block-bootstrap tail-axis columns and refit HST peak and width."""
	if samples == 0:
		return np.empty(0), np.empty(0), np.empty((0, len(across)))
	rng = np.random.default_rng(seed)
	column_count = rectangle.shape[1]
	block_length = min(max(1, block_length), column_count)
	block_count = int(np.ceil(column_count / block_length))
	amplitude, sigma, profiles = [], [], []
	for _ in range(samples):
		starts = rng.integers(0, column_count - block_length + 1, size=block_count)
		indices = np.concatenate([np.arange(start, start + block_length) for start in starts])[:column_count]
		profile = np.nanmean(rectangle[:, indices], axis=1)
		try:
			fit = fit_gaussian_profile(across, profile)
		except (RuntimeError, ValueError):
			continue
		amplitude.append(fit["amplitude"])
		sigma.append(fit["sigma_px"])
		profiles.append(profile)
	return np.asarray(amplitude), np.asarray(sigma), np.asarray(profiles)


def bootstrap_summary(values: np.ndarray, nominal: float) -> dict[str, float]:
	if len(values) < 10:
		raise ValueError("Too few successful bootstrap fits")
	p16, p50, p84 = np.percentile(values, (16.0, 50.0, 84.0))
	return {
		"nominal": nominal, "p16": float(p16), "median": float(p50), "p84": float(p84),
		"minus": float(max(nominal - p16, 0.0)), "plus": float(max(p84 - nominal, 0.0)),
		"scale": float(max(0.5 * (p84 - p16), np.finfo(float).tiny)),
	}


def covariance_summary(nominal: float, variance: float) -> dict[str, float]:
	"""Fallback uncertainty when bootstrap sampling is explicitly disabled."""
	scale = float(max(np.sqrt(max(variance, 0.0)), np.finfo(float).tiny))
	return {"nominal": nominal, "p16": nominal - scale, "median": nominal,
		"p84": nominal + scale, "minus": scale, "plus": scale, "scale": scale}


def project_snapshot(path: Path) -> dict[str, np.ndarray | float]:
	"""Apply the established viewing projection and Fabio radiometry to one size."""
	with path.open("rb") as handle:
		data = pickle.load(handle)
	p_t = data["p_t"][0]
	particle_id = p_t[4:, 0].astype(np.int64)
	r_earth, r_sun, r_dust = p_t[3, 1:4], p_t[2, 1:4], p_t[4:, 1:4]
	r_dust2earth, r_dust2sun = r_earth - r_dust, r_sun - r_dust
	d_pc = np.linalg.norm(r_dust2earth, axis=1)
	d_ps = np.linalg.norm(r_dust2sun, axis=1)
	cos_alpha = np.einsum("ij,ij->i", r_dust2sun, r_dust2earth) / (d_pc * d_ps)
	alpha = np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))
	radius, albedo, au = float(data["radius_dust"]), 0.15, 1.495978707e11
	m_10 = 5.0 * np.log10(1329.0 / (2e-3 * radius * np.sqrt(albedo)))
	visual_magnitude = m_10 + 5.0 * np.log10(d_pc * d_ps / au**2) + 0.013 * alpha
	flux = 3.44e-8 * 10.0 ** ((0.03 - visual_magnitude) / 2.5)

	rotation = np.array([
		[-0.703595792353257, -0.710438191316344, 0.015183454875444],
		[0.702824020343859, -0.692584740738747, 0.162372329303790],
		[-0.104839674791979, 0.124915784491013, 0.986612735258626],
	])
	obliquity = np.radians(23.4392911)
	sky_north = rotation @ np.array([0.0, np.sin(obliquity), np.cos(obliquity)])
	l1 = np.cross(sky_north, r_earth)
	l2 = np.cross(r_earth, l1)
	l1, l2 = l1 / np.linalg.norm(l1), l2 / np.linalg.norm(l2)
	return {
		"particle_id": particle_id, "x_proj_m": r_dust @ l1, "y_proj_m": r_dust @ l2,
		"flux": flux, "radius_m": radius,
	}


def velocity_bin_maps(
	projected: dict, velocity_bins: dict, x_edges_km: np.ndarray, y_edges_km: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
	"""Histogram one size into five ID-selected radiometric basis images."""
	bin_index, matched = map_particle_bins(projected["particle_id"], velocity_bins)
	valid = matched & np.isfinite(projected["x_proj_m"]) & np.isfinite(projected["y_proj_m"]) & np.isfinite(projected["flux"])
	bin_count = len(velocity_bins["bin_medians"])
	maps, _ = np.histogramdd(
		(projected["y_proj_m"][valid], projected["x_proj_m"][valid], bin_index[valid]),
		bins=(y_edges_km * 1e3, x_edges_km * 1e3, np.arange(bin_count + 1) - 0.5),
		weights=projected["flux"][valid],
	)
	pixel_fov = np.radians(0.04 / 3600.0)
	maps *= (2.7554e-8 / 3.44e-8) / pixel_fov**2
	counts = np.bincount(bin_index[matched], minlength=bin_count)
	return maps, counts


def load_source_weights(fit_dir: Path, size_start: int, size_end: int, size_step: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Associate named w_r.csv rows with run numbers encoded in the fit folder."""
	match = re.search(r"_(\d+)-(\d+)_step(\d+)$", fit_dir.name)
	if not match:
		raise ValueError(f"Cannot infer source run numbers from {fit_dir.name}")
	source_start, source_end, source_step = map(int, match.groups())
	source_runs = np.arange(source_start, source_end + 1, source_step)
	with (fit_dir / "w_r.csv").open(newline="") as handle:
		rows = list(csv.DictReader(handle))
	if len(rows) != len(source_runs):
		raise ValueError("w_r.csv row count does not match run range encoded in fit directory")
	lookup = {run: row for run, row in zip(source_runs, rows)}
	runs = np.arange(size_start, size_end + 1, size_step)
	missing = [run for run in runs if run not in lookup]
	if missing:
		raise ValueError(f"Requested run numbers absent from source fit: {missing[:5]}")
	radius = np.array([float(lookup[run]["radius"]) for run in runs])
	weights = np.array([float(lookup[run]["weights"]) for run in runs])
	return runs, radius, weights


def build_basis_profiles(
	runs: np.ndarray, simulation_dir: Path, velocity_bins: dict, x_edges: np.ndarray,
	y_edges: np.ndarray, sample_y: np.ndarray, sample_x: np.ndarray,
	convolve_psf: bool, psf_sigma_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Project each size once and cache only its five transverse profiles."""
	profiles, radii, snapshot_counts = [], [], []
	for index, run in enumerate(runs, 1):
		print(f"Building transverse bases {index}/{len(runs)}: run {run}", flush=True)
		projected = project_snapshot(simulation_dir / f"{run:03d}_snapshots.pkl")
		maps, counts = velocity_bin_maps(projected, velocity_bins, x_edges, y_edges)
		maps = apply_psf(maps, convolve_psf, psf_sigma_px)
		profiles.append(np.stack([
			np.mean(resample_tail(maps[:, :, k], sample_y, sample_x, 0.0), axis=1)
			for k in range(maps.shape[2])
		], axis=0))
		radii.append(projected["radius_m"])
		snapshot_counts.append(counts)
	return np.asarray(profiles), np.asarray(radii), np.asarray(snapshot_counts)


def relative_weights(radius: np.ndarray, bin_medians: np.ndarray, log10_v0: float, beta: float) -> tuple[np.ndarray, np.ndarray]:
	"""Evaluate the half-Gaussian velocity weighting, including the factor 1/2."""
	reference_radius = np.exp(np.mean(np.log(radius)))
	sigma_v = 10.0**log10_v0 * (radius / reference_radius) ** beta
	delta_v = bin_medians - bin_medians[0]
	q = np.exp(-0.5 * (delta_v[None, :] / sigma_v[:, None]) ** 2)
	return q, sigma_v


def synthesize_profile(basis_profiles: np.ndarray, size_weights: np.ndarray, q: np.ndarray) -> np.ndarray:
	return np.einsum("skb,sk,s->b", basis_profiles, q, size_weights)


def fit_velocity_law(
	basis_profiles: np.ndarray, radius: np.ndarray, size_weights: np.ndarray,
	bin_medians: np.ndarray, across: np.ndarray, hst_fit: dict, amplitude_error: float,
	sigma_error: float, beta_bounds: tuple[float, float],
) -> dict:
	"""Fit one nominal log10(v0), beta pair to HST amplitude and sigma."""
	positive_delta = bin_medians[1:] - bin_medians[0]
	log_bounds = (np.log10(max(positive_delta.min() * 1e-2, 1e-8)), np.log10(positive_delta.max() * 1e2))

	def residual(parameters):
		q, _ = relative_weights(radius, bin_medians, *parameters)
		profile = synthesize_profile(basis_profiles, size_weights, q)
		fit = fit_gaussian_profile(across, profile)
		return ((fit["amplitude"] - hst_fit["amplitude"]) / amplitude_error,
			(fit["sigma_px"] - hst_fit["sigma_px"]) / sigma_error)

	# A small deterministic grid supplies a robust start for the local optimizer.
	grid = ((log_v0, beta) for log_v0 in np.linspace(*log_bounds, 15)
		for beta in np.linspace(*beta_bounds, 15))
	initial = min(grid, key=lambda parameters: np.sum(np.square(residual(parameters))))
	result = least_squares(residual, initial, bounds=((log_bounds[0], beta_bounds[0]), (log_bounds[1], beta_bounds[1])))
	q, sigma_v = relative_weights(radius, bin_medians, *result.x)
	profile = synthesize_profile(basis_profiles, size_weights, q)
	profile_fit = fit_gaussian_profile(across, profile)
	return {
		"log10_v0": float(result.x[0]), "v0_cm_s": float(10.0**result.x[0]),
		"beta": float(result.x[1]), "reference_radius_m": float(np.exp(np.mean(np.log(radius)))),
		"v0_bounds_cm_s": [float(10.0**log_bounds[0]), float(10.0**log_bounds[1])],
		"beta_bounds": list(beta_bounds),
		"v0_at_bound": bool(np.isclose(result.x[0], log_bounds[0], atol=1e-5) or np.isclose(result.x[0], log_bounds[1], atol=1e-5)),
		"beta_at_bound": bool(np.isclose(result.x[1], beta_bounds[0], atol=1e-5) or np.isclose(result.x[1], beta_bounds[1], atol=1e-5)),
		"q": q, "sigma_v_cm_s": sigma_v, "profile": profile, "profile_fit": profile_fit,
		"chi2": float(np.sum(result.fun**2)), "success": bool(result.success), "message": result.message,
	}


def write_weight_table(
	path: Path, runs: np.ndarray, radius: np.ndarray, size_weights: np.ndarray,
	velocity_bins: dict, result: dict, snapshot_counts: np.ndarray,
) -> None:
	with path.open("w", newline="") as handle:
		writer = csv.writer(handle)
		writer.writerow(("run_number", "radius_m", "vperp_bin", "vperp_lower_cm_s", "vperp_upper_cm_s", "vperp_median_cm_s", "sigma_v_cm_s", "w_r", "q_kj", "w_vperp_r", "initial_particle_count", "snapshot_particle_count"))
		initial_counts = np.bincount(velocity_bins["bin_index"], minlength=len(velocity_bins["bin_medians"]))
		for j, run in enumerate(runs):
			for k, median in enumerate(velocity_bins["bin_medians"]):
				writer.writerow((run, radius[j], k, velocity_bins["bin_edges"][k], velocity_bins["bin_edges"][k + 1], median, result["sigma_v_cm_s"][j], size_weights[j], result["q"][j, k], size_weights[j] * result["q"][j, k], initial_counts[k], snapshot_counts[j, k]))


def build_final_image(
	runs: np.ndarray, simulation_dir: Path, velocity_bins: dict, x_edges: np.ndarray,
	y_edges: np.ndarray, size_weights: np.ndarray, q: np.ndarray,
	convolve_psf: bool, psf_sigma_px: float,
) -> np.ndarray:
	"""Make the optimal 2D image in a second streaming pass over the snapshots."""
	image = np.zeros((len(y_edges) - 1, len(x_edges) - 1), dtype=float)
	for j, run in enumerate(runs):
		print(f"Synthesizing final image {j + 1}/{len(runs)}: run {run}", flush=True)
		projected = project_snapshot(simulation_dir / f"{run:03d}_snapshots.pkl")
		maps, _ = velocity_bin_maps(projected, velocity_bins, x_edges, y_edges)
		image += np.einsum("yxk,k->yx", maps, size_weights[j] * q[j])
	return apply_psf(image, convolve_psf, psf_sigma_px)


def plot_profile_comparison(
	path: Path, across: np.ndarray, hst_profile: np.ndarray, hst_fit: dict,
	bootstrap_profiles: np.ndarray, synthetic_profile: np.ndarray, synthetic_fit: dict,
) -> None:
	fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
	if len(bootstrap_profiles):
		low, high = np.nanpercentile(bootstrap_profiles, (16.0, 84.0), axis=0)
		ax.fill_between(across, low, high, color="#3568A8", alpha=0.18, label="HST bootstrap 16–84%")
	ax.plot(across, hst_profile, color="#2457A7", lw=1.8, label="HST profile")
	ax.plot(across, gaussian_profile(across, hst_fit["amplitude"], hst_fit["center_px"], hst_fit["sigma_px"]), color="#2457A7", ls="--", lw=2, label=fr"HST Gaussian ($\sigma={hst_fit['sigma_px']:.2f}$ px)")
	ax.plot(across, synthetic_profile, color="#D55E00", lw=1.8, label="Synthetic profile")
	ax.plot(across, gaussian_profile(across, synthetic_fit["amplitude"], synthetic_fit["center_px"], synthetic_fit["sigma_px"]), color="#D55E00", ls="--", lw=2, label=fr"Synthetic Gaussian ($\sigma={synthetic_fit['sigma_px']:.2f}$ px)")
	ax.set(xlabel="Transverse distance from tail axis [pixels]", ylabel=r"Background-subtracted brightness [$W\,m^{-2}\,\mu m^{-1}\,sr^{-1}$]")
	ax.grid(alpha=0.2)
	ax.legend(frameon=False)
	fig.savefig(path, dpi=300, bbox_inches="tight")
	plt.close(fig)


def mirrored_output_dir(root: Path, fit_dir: Path) -> Path:
	return root / fit_dir.parents[1].name / fit_dir.parent.name / fit_dir.name


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--day-code", default="day_64.44")
	parser.add_argument("--fit-dir", type=Path, required=True, help="Original lambda2 fit directory containing w_r.csv")
	parser.add_argument("--size-start", type=int, default=370)
	parser.add_argument("--size-end", type=int, default=500)
	parser.add_argument("--size-step", type=int, default=1)
	parser.add_argument("--tail-start-fraction", type=float, default=None)
	parser.add_argument("--tail-end-fraction", type=float, default=1.0)
	parser.add_argument("--transverse-half-width-factor", type=float, default=10.0)
	parser.add_argument("--bootstrap-samples", type=int, default=500)
	parser.add_argument("--bootstrap-block-px", type=int, default=None, help="Default: rounded nucleus radius")
	parser.add_argument("--random-seed", type=int, default=42)
	parser.add_argument("--beta-min", type=float, default=-3.0)
	parser.add_argument("--beta-max", type=float, default=3.0)
	parser.add_argument("--convolve-psf", action="store_true")
	parser.add_argument("--psf-sigma-px", type=float, default=1.0)
	parser.add_argument("--hst-path", type=Path)
	parser.add_argument("--simulation-dir", type=Path)
	parser.add_argument("--metadata-path", type=Path)
	parser.add_argument("--background-path", type=Path)
	parser.add_argument("--velocity-bins", type=Path, default=HERE / "velocity_cone_analysis" / "vperp_bins_5.npz")
	parser.add_argument("--output-root", type=Path, default=ROOT / "longterm_anal" / "transverse_velocity_fits")
	return parser.parse_args()

"""
python fit_transverse_spreading.py \
	--fit-dir /Users/linfel/um_research/didymos/longterm_anal/old_dilate1_LinearChi2_differentSizeRange/day_64.44_dilate1_LinearChi2_Lam2_Sweep/Lam2_0.0005/day_64.44_370-500_step1 \
	--day-code day_64.44 \
	--tail-end-fraction 0.75 \
	--transverse-half-width-factor 15 \


"""

def main() -> None:
	args = parse_args()
	args.fit_dir = args.fit_dir.resolve()
	output_dir = mirrored_output_dir(args.output_root, args.fit_dir)
	print(args.fit_dir)
	print(output_dir)
	print(args.tail_start_fraction)
	output_dir.mkdir(parents=True, exist_ok=True)
	noise_root = ROOT / "hst_noise_analysis" / f"{args.day_code}_bg_noise_dilate1_tailmask_new"
	metadata_path = args.metadata_path or noise_root / "method1_tail_mask_metadata.json"
	background_path = args.background_path or noise_root / "background_noise_method_comparison.csv"
	hst_path = args.hst_path or ROOT / "hst_raw_JianyangLi" / image_fit.day_hstfile_mapping[args.day_code]
	simulation_dir = args.simulation_dir or ROOT / "data_high_longterm_snapshot_data" / f"{args.day_code}_interp"
	metadata = read_json(metadata_path)
	background, noise_std = read_background(background_path)
	velocity_bins = load_velocity_bins(args.velocity_bins)
	runs, source_radius, size_weights = load_source_weights(args.fit_dir, args.size_start, args.size_end, args.size_step)

	hst_data, x_edges, y_edges, pixel_km, _ = image_fit.load_observation_image(str(hst_path), args.day_code, "intensity", str(output_dir))
	along, across, sample_y, sample_x, start_fraction = tail_sampling_grid(
		metadata, args.tail_start_fraction, args.tail_end_fraction, args.transverse_half_width_factor
	)
	hst_rectangle = resample_tail(hst_data - background, sample_y, sample_x, np.nan)
	hst_profile = np.nanmean(hst_rectangle, axis=1)
	hst_fit = fit_gaussian_profile(across, hst_profile)
	block_px = args.bootstrap_block_px or max(1, round(float(metadata["nucleus_radius_px"])))
	boot_a, boot_sigma, boot_profiles = bootstrap_hst_profile(
		hst_rectangle, across, args.bootstrap_samples, block_px, args.random_seed
	)
	if args.bootstrap_samples:
		amplitude_uncertainty = bootstrap_summary(boot_a, hst_fit["amplitude"])
		sigma_uncertainty = bootstrap_summary(boot_sigma, hst_fit["sigma_px"])
	else:
		covariance = np.asarray(hst_fit["covariance"])
		amplitude_uncertainty = covariance_summary(hst_fit["amplitude"], covariance[0, 0])
		sigma_uncertainty = covariance_summary(hst_fit["sigma_px"], covariance[2, 2])

	# Cached 1D bases make repeated model optimization inexpensive. The cache key
	# includes every setting that changes the resampling or particle selection.
	cache_path = output_dir / "transverse_basis_profiles.npz"
	cache_settings = json.dumps({
		"runs": runs.tolist(), "velocity_bins": str(args.velocity_bins.resolve()),
		"velocity_bins_mtime": args.velocity_bins.stat().st_mtime_ns,
		"start_fraction": start_fraction, "end_fraction": args.tail_end_fraction,
		"half_width_factor": args.transverse_half_width_factor,
		"convolve_psf": args.convolve_psf, "psf_sigma_px": args.psf_sigma_px,
	}, sort_keys=True)
	if cache_path.exists():
		with np.load(cache_path) as cache:
			cache_matches = cache["settings"].item() == cache_settings
			if cache_matches:
				basis_profiles = cache["basis_profiles"]
				projected_radius = cache["projected_radius"]
				snapshot_counts = cache["snapshot_counts"]
	if not cache_path.exists() or not cache_matches:
		basis_profiles, projected_radius, snapshot_counts = build_basis_profiles(
			runs, simulation_dir, velocity_bins, x_edges, y_edges, sample_y, sample_x,
			args.convolve_psf, args.psf_sigma_px,
		)
		np.savez_compressed(cache_path, settings=cache_settings, basis_profiles=basis_profiles,
			projected_radius=projected_radius, snapshot_counts=snapshot_counts)
	if not np.allclose(projected_radius, source_radius, rtol=1e-7, atol=0.0):
		raise ValueError("Simulation radii do not match w_r.csv radii")
	result = fit_velocity_law(
		basis_profiles, source_radius, size_weights, velocity_bins["bin_medians"], across,
		hst_fit, amplitude_uncertainty["scale"], sigma_uncertainty["scale"],
		(args.beta_min, args.beta_max),
	)
	within_amplitude = amplitude_uncertainty["p16"] <= result["profile_fit"]["amplitude"] <= amplitude_uncertainty["p84"]
	within_sigma = sigma_uncertainty["p16"] <= result["profile_fit"]["sigma_px"] <= sigma_uncertainty["p84"]
	final_image = build_final_image(
		runs, simulation_dir, velocity_bins, x_edges, y_edges, size_weights, result["q"],
		args.convolve_psf, args.psf_sigma_px,
	)

	h5_path = output_dir / "I_fit_vperp.h5"
	with h5py.File(h5_path, "w") as handle:
		dataset = handle.create_dataset("intensity", data=final_image, compression="gzip", compression_opts=4)
		dataset.attrs["day_code"] = args.day_code
		dataset.attrs["convolve_psf"] = args.convolve_psf
		dataset.attrs["psf_sigma_px"] = args.psf_sigma_px
	image_fit.plot_fitted_image(final_image.copy(), pixel_km, -8, str(output_dir / "I_fit_vperp.png"))
	write_weight_table(output_dir / "w_vperp_r.csv", runs, source_radius, size_weights, velocity_bins, result, snapshot_counts)
	plot_profile_comparison(
		output_dir / "transverse_profile_comparison.png", across, hst_profile, hst_fit,
		boot_profiles, result["profile"], result["profile_fit"],
	)

	summary = {
		"day_code": args.day_code, "fit_dir": str(args.fit_dir), "output_dir": str(output_dir),
		"run_numbers": {"start": args.size_start, "end": args.size_end, "step": args.size_step, "count": len(runs)},
		"tail_sampling": {"start_fraction": start_fraction, "end_fraction": args.tail_end_fraction, "along_pixel_count": len(along), "transverse_half_width_factor": args.transverse_half_width_factor, "across_pixel_count": len(across)},
		"background": {"level": background, "noise_std": noise_std},
		"hst_gaussian": hst_fit, "hst_bootstrap_samples_requested": args.bootstrap_samples,
		"hst_bootstrap_samples_successful": len(boot_a), "hst_amplitude_uncertainty": amplitude_uncertainty,
		"hst_sigma_uncertainty": sigma_uncertainty, "bootstrap_block_px": block_px,
		"velocity_law": {key: value for key, value in result.items() if key not in {"q", "sigma_v_cm_s", "profile", "profile_fit"}},
		"synthetic_gaussian": result["profile_fit"],
		"fit_assessment": {"amplitude_within_hst_1sigma": within_amplitude,
			"sigma_within_hst_1sigma": within_sigma, "both_within_hst_1sigma": within_amplitude and within_sigma},
		"psf": {"enabled": args.convolve_psf, "sigma_px": args.psf_sigma_px},
		"outputs": {"image_h5": str(h5_path), "image_png": str(output_dir / "I_fit_vperp.png"), "profile_plot": str(output_dir / "transverse_profile_comparison.png"), "weights_csv": str(output_dir / "w_vperp_r.csv")},
	}
	(output_dir / "transverse_spreading_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
	print(f"Best v0: {result['v0_cm_s']:.6g} cm/s")
	print(f"Best beta: {result['beta']:.6g}")
	print(f"chi2(A, sigma): {result['chi2']:.6g}")
	print(f"Outputs: {output_dir}")


if __name__ == "__main__":
	main()
