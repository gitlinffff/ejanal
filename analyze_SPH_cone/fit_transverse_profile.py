#!/usr/bin/env python3
"""Fit the full HST transverse profile with size-by-v_perp weights."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import shift as shift_profile
from scipy.optimize import least_squares

import analyze_velocity_cone as velocity_cone
import fit_transverse_spreading as common


HERE = Path(__file__).resolve().parent
ROOT = common.ROOT


def velocity_bins_from_reference(reference: dict, count: int) -> dict[str, np.ndarray]:
	"""Re-bin the stored particle v_perp values without rereading the SPH table."""
	bins = velocity_cone.quantile_velocity_bins(reference["v_perp"], count)
	return {"particle_id": reference["particle_id"], "v_perp": reference["v_perp"], **bins}


def load_resampled_weights(
	fit_dir: Path, size_start: int, size_end: int, size_step: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""Select simulation sizes and aggregate omitted w_r values to their nearest run."""
	all_runs, all_radius, all_weights = common.load_source_weights(fit_dir, size_start, size_end, 1)
	selected_runs = np.arange(size_start, size_end + 1, size_step)
	selected_at = np.searchsorted(all_runs, selected_runs)
	if np.any(all_runs[selected_at] != selected_runs):
		raise ValueError("Selected runs do not lie on the source w_r grid")

	# Nearest-neighbour quadrature preserves the total w_r when the size grid is thinned.
	nearest = np.abs(all_runs[:, None] - selected_runs[None, :]).argmin(axis=1)
	effective_weights = np.bincount(nearest, weights=all_weights, minlength=len(selected_runs))
	return selected_runs, all_radius[selected_at], all_weights[selected_at], effective_weights


def block_bootstrap_profiles(
	rectangle: np.ndarray, samples: int, block_length: int, seed: int,
) -> np.ndarray:
	"""Bootstrap contiguous tail-axis blocks and return mean transverse profiles."""
	if samples <= 0:
		return np.empty((0, rectangle.shape[0]))
	column_count = rectangle.shape[1]
	block_length = min(max(1, block_length), column_count)
	block_count = int(np.ceil(column_count / block_length))
	rng = np.random.default_rng(seed)
	profiles = np.empty((samples, rectangle.shape[0]))
	for sample in range(samples):
		starts = rng.integers(0, column_count - block_length + 1, block_count)
		indices = np.concatenate([np.arange(start, start + block_length) for start in starts])[:column_count]
		profiles[sample] = np.nanmean(rectangle[:, indices], axis=1)
	return profiles


def profile_errors(
	bootstrap_profiles: np.ndarray, noise_std: float, along_count: int,
) -> np.ndarray:
	"""Combine block-bootstrap scatter with the mean-profile detector-noise floor."""
	noise_floor = noise_std / np.sqrt(max(along_count, 1))
	if len(bootstrap_profiles) < 2:
		return np.full(bootstrap_profiles.shape[1], noise_floor)
	return np.maximum(np.nanstd(bootstrap_profiles, axis=0, ddof=1), noise_floor)


def build_basis_profiles(
	runs: np.ndarray, simulation_dir: Path, velocity_bins: dict,
	x_edges: np.ndarray, y_edges: np.ndarray, sample_y: np.ndarray, sample_x: np.ndarray,
	convolve_psf: bool, psf_sigma_px: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Project each sampled size and retain only its transverse basis profiles."""
	profiles, radii, snapshot_counts = [], [], []
	for index, run in enumerate(runs, 1):
		print(f"Building bases {index}/{len(runs)}: run {run}", flush=True)
		projected = common.project_snapshot(simulation_dir / f"{run:03d}_snapshots.pkl")
		maps, counts = common.velocity_bin_maps(projected, velocity_bins, x_edges, y_edges)
		maps = common.apply_psf(maps, convolve_psf, psf_sigma_px)
		profiles.append(np.stack([
			np.mean(common.resample_tail(maps[:, :, k], sample_y, sample_x, 0.0), axis=1)
			for k in range(maps.shape[2])
		]))
		radii.append(projected["radius_m"])
		snapshot_counts.append(counts)
	return np.asarray(profiles), np.asarray(radii), np.asarray(snapshot_counts)


def relative_weights(logit_ratios: np.ndarray) -> np.ndarray:
	"""Map unconstrained ratios to q[:, 0] = 1 and 1 >= q[:, k] >= q[:, k+1]."""
	ratios = 1.0 / (1.0 + np.exp(-np.clip(logit_ratios, -30.0, 30.0)))
	return np.column_stack((np.ones(len(ratios)), np.cumprod(ratios, axis=1)))


def synthesize_unit_weight_profile(
	basis_profiles: np.ndarray, size_weights: np.ndarray, shift_px: float = 0.0,
) -> np.ndarray:
	"""Synthesize the no-v_perp-fit reference with every q_sk fixed to one."""
	q_ones = np.ones(basis_profiles.shape[:2])
	profile = common.synthesize_profile(basis_profiles, size_weights, q_ones)
	if shift_px != 0.0:
		profile = shift_profile(profile, shift_px, order=1, mode="constant", cval=0.0, prefilter=False)
	return profile


def fit_profile(
	basis_profiles: np.ndarray, size_weights: np.ndarray, observed: np.ndarray,
	errors: np.ndarray, across: np.ndarray, fit_mask: np.ndarray, max_shift_px: float,
	lambda_size: float, lambda_velocity: float, monotonic_weights: bool = False,
	baseline_order: str = "linear",
) -> dict:
	"""Fit dust weights and a residual local baseline to every valid profile pixel."""
	size_count, bin_count, _ = basis_profiles.shape
	weight_count = size_count * (bin_count - 1)
	baseline_count = {"none": 0, "constant": 1, "linear": 2}[baseline_order]
	initial = np.ones(weight_count)
	lower = np.zeros_like(initial)
	upper = np.full_like(initial, np.inf)
	if monotonic_weights:
		initial_ratio = 0.75
		initial[:] = np.log(initial_ratio / (1.0 - initial_ratio))
		lower[:], upper[:] = -15.0, 15.0
	if baseline_count:
		initial = np.r_[initial, np.zeros(baseline_count)]
		lower = np.r_[lower, np.full(baseline_count, -np.inf)]
		upper = np.r_[upper, np.full(baseline_count, np.inf)]
	if max_shift_px > 0.0:
		initial, lower, upper = np.r_[initial, 0.0], np.r_[lower, -max_shift_px], np.r_[upper, max_shift_px]
	baseline_scale = float(np.nanmedian(errors[fit_mask]))
	across_scale = float(max(np.max(np.abs(across[fit_mask])), 1.0))

	def evaluate(parameters: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		weight_parameters = parameters[:weight_count]
		if monotonic_weights:
			q = relative_weights(weight_parameters.reshape(size_count, bin_count - 1))
		else:
			q = np.column_stack((np.ones(size_count),
				weight_parameters.reshape(size_count, bin_count - 1)))
		synthetic = common.synthesize_profile(basis_profiles, size_weights, q)
		if max_shift_px > 0.0:
			synthetic = shift_profile(synthetic, parameters[-1], order=1, mode="constant", cval=0.0, prefilter=False)
		baseline_parameters = parameters[weight_count:weight_count + baseline_count]
		baseline = np.zeros_like(observed)
		if baseline_count >= 1:
			baseline += baseline_parameters[0] * baseline_scale
		if baseline_count == 2:
			baseline += baseline_parameters[1] * baseline_scale * across / across_scale
		return q, synthetic, baseline, synthetic + baseline

	def residual(parameters: np.ndarray) -> np.ndarray:
		q, _, _, model = evaluate(parameters)
		parts = [(model[fit_mask] - observed[fit_mask]) / errors[fit_mask]]
		if lambda_size > 0.0 and size_count > 2:
			parts.append(np.sqrt(lambda_size) * np.diff(q[:, 1:], n=2, axis=0).ravel())
		if lambda_velocity > 0.0 and bin_count > 2:
			parts.append(np.sqrt(lambda_velocity) * np.diff(q, n=2, axis=1).ravel())
		return np.concatenate(parts)

	result = least_squares(residual, initial, bounds=(lower, upper), max_nfev=2_000, verbose=1)
	q, synthetic, baseline, model = evaluate(result.x)
	data_residual = (model[fit_mask] - observed[fit_mask]) / errors[fit_mask]
	n_data = int(fit_mask.sum())
	n_parameters = weight_count + baseline_count + int(max_shift_px > 0.0)
	chi2 = float(data_residual @ data_residual)
	baseline_parameters = result.x[weight_count:weight_count + baseline_count]
	b0 = float(baseline_parameters[0] * baseline_scale) if baseline_count else 0.0
	b1 = float(baseline_parameters[1] * baseline_scale / across_scale) if baseline_count == 2 else 0.0
	return {
		"q": q, "profile": model, "synthetic_profile": synthetic,
		"baseline_profile": baseline, "baseline_order": baseline_order,
		"baseline_b0": b0, "baseline_b1_per_px": b1,
		"shift_px": float(result.x[-1]) if max_shift_px > 0.0 else 0.0,
		"chi2": chi2, "reduced_chi2": chi2 / max(n_data - n_parameters, 1),
		"weighted_rmse": float(np.sqrt(np.mean(data_residual**2))),
		"rmse": float(np.sqrt(np.mean((model[fit_mask] - observed[fit_mask]) ** 2))),
		"aic": chi2 + 2.0 * n_parameters,
		"bic": chi2 + np.log(n_data) * n_parameters,
		"n_data": n_data, "nominal_parameter_count": n_parameters,
		"success": bool(result.success), "message": result.message, "nfev": int(result.nfev),
	}


def write_weight_table(
	path: Path, runs: np.ndarray, radius: np.ndarray, sampled_weights: np.ndarray,
	effective_weights: np.ndarray, velocity_bins: dict, result: dict,
	snapshot_counts: np.ndarray,
) -> None:
	initial_counts = np.bincount(velocity_bins["bin_index"], minlength=len(velocity_bins["bin_medians"]))
	with path.open("w", newline="") as handle:
		writer = csv.writer(handle)
		writer.writerow(("run_number", "radius_m", "vperp_bin", "vperp_lower_cm_s",
			"vperp_upper_cm_s", "vperp_median_cm_s", "source_w_r", "effective_w_r",
			"q_vperp_r", "w_vperp_r", "initial_particle_count", "snapshot_particle_count"))
		for j, run in enumerate(runs):
			for k, median in enumerate(velocity_bins["bin_medians"]):
				writer.writerow((run, radius[j], k, velocity_bins["bin_edges"][k],
					velocity_bins["bin_edges"][k + 1], median, sampled_weights[j],
					effective_weights[j], result["q"][j, k],
					effective_weights[j] * result["q"][j, k], initial_counts[k], snapshot_counts[j, k]))


def plot_profile_comparison(
	path: Path, across: np.ndarray, observed: np.ndarray, errors: np.ndarray,
	bootstrap_profiles: np.ndarray, synthetic: np.ndarray, baseline: np.ndarray,
	model: np.ndarray, unit_weight_model: np.ndarray, fit_mask: np.ndarray,
) -> None:
	fig, ax = common.plt.subplots(figsize=(9, 5.5), constrained_layout=True)
	if len(bootstrap_profiles):
		low, high = np.nanpercentile(bootstrap_profiles, (16.0, 84.0), axis=0)
		ax.fill_between(across, low, high, color="#3568A8", alpha=0.18, label="HST bootstrap 16-84%")
	else:
		ax.fill_between(across, observed - errors, observed + errors, color="#3568A8", alpha=0.18)
	ax.plot(across, observed, color="#2457A7", lw=1.8, label="HST profile")
	ax.plot(across, model, color="#D55E00", lw=1.8, label="Dust + fitted baseline")
	ax.plot(across, synthetic, color="#2A9D8F", lw=1.5, ls="--", label="Synthetic dust only")
	ax.plot(across, unit_weight_model, color="#7B2CBF", lw=1.5, ls="-.",
		label=r"$q_{sk}=1$ dust + fitted baseline")
	ax.plot(across, baseline, color="#555555", lw=1.2, ls=":", label="Fitted residual baseline")
	ax.axvspan(across[fit_mask][0], across[fit_mask][-1], color="black", alpha=0.035, label="Fitted pixels")
	ax.set(xlabel="Transverse distance from tail axis [pixels]",
		ylabel=r"Background-subtracted brightness [$W\,m^{-2}\,\mu m^{-1}\,sr^{-1}$]")
	ax.grid(alpha=0.2)
	ax.legend(frameon=False)
	fig.savefig(path, dpi=300, bbox_inches="tight")
	common.plt.close(fig)


def plot_bin_count_comparison(path: Path, comparison: list[dict]) -> None:
	"""Plot profile mismatch and complexity penalty for the bin-count sweep."""
	ordered = sorted(comparison, key=lambda item: item["vperp_bin_count"])
	counts = np.array([item["vperp_bin_count"] for item in ordered])
	rmse = np.array([item["weighted_rmse"] for item in ordered])
	bic = np.array([item["bic"] for item in ordered])
	fig, ax = common.plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
	ax.plot(counts, rmse, "o-", color="#2457A7", label="Weighted profile RMSE")
	ax.set(xlabel=r"Number of $v_\perp$ bins", ylabel="Weighted profile RMSE")
	ax.grid(alpha=0.2)
	other = ax.twinx()
	other.plot(counts, bic - bic.min(), "s--", color="#D55E00", label=r"$\Delta$BIC")
	other.set_ylabel(r"$\Delta$BIC (nominal parameter count)")
	lines = ax.lines + other.lines
	ax.legend(lines, [line.get_label() for line in lines], frameon=False)
	fig.savefig(path, dpi=300, bbox_inches="tight")
	common.plt.close(fig)


def build_final_image(
	runs: np.ndarray, simulation_dir: Path, velocity_bins: dict, x_edges: np.ndarray,
	y_edges: np.ndarray, effective_weights: np.ndarray, q: np.ndarray,
	convolve_psf: bool, psf_sigma_px: float,
) -> np.ndarray:
	image = np.zeros((len(y_edges) - 1, len(x_edges) - 1))
	for j, run in enumerate(runs):
		print(f"Synthesizing image {j + 1}/{len(runs)}: run {run}", flush=True)
		projected = common.project_snapshot(simulation_dir / f"{run:03d}_snapshots.pkl")
		maps, _ = common.velocity_bin_maps(projected, velocity_bins, x_edges, y_edges)
		image += np.einsum("yxk,k->yx", maps, effective_weights[j] * q[j])
	return common.apply_psf(image, convolve_psf, psf_sigma_px)


def parse_bin_counts(value: str) -> list[int]:
	counts = sorted(set(int(item) for item in value.split(",")))
	if not counts or counts[0] < 2:
		raise argparse.ArgumentTypeError("v_perp bin counts must be comma-separated integers >= 2")
	return counts


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--fit-dir", type=Path, required=True, help="Original fit directory containing w_r.csv")
	parser.add_argument("--day-code", default="day_64.44")
	parser.add_argument("--vperp-bin-counts", type=parse_bin_counts, default=parse_bin_counts("3,5,7,9,11"))
	parser.add_argument("--velocity-reference", type=Path,
		default=HERE / "velocity_cone_analysis" / "vperp_bins_5.npz")
	parser.add_argument("--size-start", type=int, default=370)
	parser.add_argument("--size-end", type=int, default=500)
	parser.add_argument("--size-step", type=int, default=5)
	parser.add_argument("--tail-start-fraction", type=float, default=None)
	parser.add_argument("--tail-end-fraction", type=float, default=1.0)
	parser.add_argument("--transverse-half-width-factor", type=float, default=10.0)
	parser.add_argument("--fit-half-width-factor", type=float, default=10.0)
	parser.add_argument("--bootstrap-samples", type=int, default=300)
	parser.add_argument("--bootstrap-block-px", type=int, default=None)
	parser.add_argument("--random-seed", type=int, default=42)
	parser.add_argument("--lambda-size", type=float, default=10.0)
	parser.add_argument("--lambda-velocity", type=float, default=10.0)
	parser.add_argument("--monotonic-weights", action="store_true",
		help="Require weights to decrease with v_perp; default fits independent nonnegative weights")
	parser.add_argument("--baseline-order", choices=("none", "constant", "linear"), default="linear",
		help="Residual background fitted jointly with dust weights; linear fits b0 + b1*across")
	parser.add_argument("--max-shift-px", type=float, default=0.0,
		help="Optional transverse registration adjustment; default keeps identical HST/model sampling")
	parser.add_argument("--convolve-psf", action="store_true")
	parser.add_argument("--psf-sigma-px", type=float, default=1.0)
	parser.add_argument("--hst-path", type=Path)
	parser.add_argument("--simulation-dir", type=Path)
	parser.add_argument("--metadata-path", type=Path)
	parser.add_argument("--background-path", type=Path)
	parser.add_argument("--output-dir", type=Path)
	parser.add_argument("--skip-final-image", action="store_true")
	return parser.parse_args()

"""
python fit_transverse_profile.py \
  --fit-dir /Users/linfel/didymos/longterm_anal/old_dilate1_LinearChi2_differentSizeRange/day_78.65_dilate1_LinearChi2_Lam2_Sweep/Lam2_0.0005/day_78.65_370-500_step1 \
  --day-code day_78.65 \
  --output-dir /Users/linfel/didymos/longterm_anal/transverse_profile_fits_exploration/day_78.65_step \
	--size-step 10 \
"""



def main() -> None:
	args = parse_args()
	if args.size_step < 1 or args.bootstrap_samples < 0:
		raise ValueError("size-step must be positive and bootstrap-samples must be nonnegative")
	if min(args.lambda_size, args.lambda_velocity, args.max_shift_px) < 0.0:
		raise ValueError("Regularization strengths and max-shift-px must be nonnegative")
	args.fit_dir = args.fit_dir.resolve()
	output_dir = args.output_dir or common.mirrored_output_dir(
		ROOT / "longterm_anal" / "transverse_profile_fits", args.fit_dir)
	output_dir.mkdir(parents=True, exist_ok=True)
	noise_root = ROOT / "hst_noise_analysis" / f"{args.day_code}_bg_noise_dilate1_tailmask_new"
	metadata_path = args.metadata_path or noise_root / "method1_tail_mask_metadata.json"
	background_path = args.background_path or noise_root / "background_noise_method_comparison.csv"
	hst_path = args.hst_path or ROOT / "hst_raw_JianyangLi" / common.image_fit.day_hstfile_mapping[args.day_code]
	simulation_dir = args.simulation_dir or ROOT / "data_high_longterm_snapshot_data" / f"{args.day_code}_interp"

	metadata = common.read_json(metadata_path)
	background, noise_std = common.read_background(background_path)
	runs, radius, sampled_weights, effective_weights = load_resampled_weights(
		args.fit_dir, args.size_start, args.size_end, args.size_step)
	hst_data, x_edges, y_edges, pixel_km, _ = common.image_fit.load_observation_image(
		str(hst_path), args.day_code, "intensity", str(output_dir))
	along, across, sample_y, sample_x, start_fraction = common.tail_sampling_grid(
		metadata, args.tail_start_fraction, args.tail_end_fraction, args.transverse_half_width_factor)
	hst_rectangle = common.resample_tail(hst_data - background, sample_y, sample_x, np.nan)
	hst_profile = np.nanmean(hst_rectangle, axis=1)
	block_px = args.bootstrap_block_px or max(1, round(float(metadata["nucleus_radius_px"])))
	bootstrap_profiles = block_bootstrap_profiles(
		hst_rectangle, args.bootstrap_samples, block_px, args.random_seed)
	errors = profile_errors(bootstrap_profiles, noise_std, len(along))
	fit_mask = (np.isfinite(hst_profile) & np.isfinite(errors) & (errors > 0.0)
		& (np.abs(across) <= args.fit_half_width_factor * float(metadata["tail_half_width_px"])))
	if fit_mask.sum() < 10:
		raise ValueError("Too few finite transverse-profile pixels were selected")

	reference = common.load_velocity_bins(args.velocity_reference)
	comparison = []
	results = {}
	for bin_count in args.vperp_bin_counts:
		case_dir = output_dir / f"vperp_bins_{bin_count}"
		case_dir.mkdir(exist_ok=True)
		velocity_bins = velocity_bins_from_reference(reference, bin_count)
		cache_path = case_dir / "transverse_basis_profiles.npz"
		cache_settings = json.dumps({
			"runs": runs.tolist(), "reference": str(args.velocity_reference.resolve()),
			"reference_mtime": args.velocity_reference.stat().st_mtime_ns,
			"start_fraction": start_fraction, "end_fraction": args.tail_end_fraction,
			"half_width_factor": args.transverse_half_width_factor,
			"psf": args.convolve_psf, "psf_sigma_px": args.psf_sigma_px,
		}, sort_keys=True)
		basis_profiles = projected_radius = snapshot_counts = None
		if cache_path.exists():
			with np.load(cache_path) as cache:
				if cache["settings"].item() == cache_settings:
					basis_profiles = cache["basis_profiles"]
					projected_radius = cache["projected_radius"]
					snapshot_counts = cache["snapshot_counts"]
		if basis_profiles is None:
			basis_profiles, projected_radius, snapshot_counts = build_basis_profiles(
				runs, simulation_dir, velocity_bins, x_edges, y_edges, sample_y, sample_x,
				args.convolve_psf, args.psf_sigma_px)
			np.savez_compressed(cache_path, settings=cache_settings, basis_profiles=basis_profiles,
				projected_radius=projected_radius, snapshot_counts=snapshot_counts)
		if not np.allclose(projected_radius, radius, rtol=1e-7, atol=0.0):
			raise ValueError("Simulation radii do not match w_r.csv radii")

		result = fit_profile(basis_profiles, effective_weights, hst_profile, errors, across, fit_mask,
			args.max_shift_px, args.lambda_size, args.lambda_velocity, args.monotonic_weights,
			args.baseline_order)
		unit_weight_dust = synthesize_unit_weight_profile(
			basis_profiles, effective_weights, result["shift_px"])
		unit_weight_model = unit_weight_dust + result["baseline_profile"]
		unit_weight_residual = ((unit_weight_model[fit_mask] - hst_profile[fit_mask])
			/ errors[fit_mask])
		unit_weight_metrics = {
			"chi2": float(unit_weight_residual @ unit_weight_residual),
			"weighted_rmse": float(np.sqrt(np.mean(unit_weight_residual**2))),
			"rmse": float(np.sqrt(np.mean(
				(unit_weight_model[fit_mask] - hst_profile[fit_mask]) ** 2))),
			"uses_fitted_baseline_without_refitting": True,
		}
		results[bin_count] = (result, velocity_bins, snapshot_counts)
		bootstrap_low, bootstrap_high = (np.nanpercentile(bootstrap_profiles, (16.0, 84.0), axis=0)
			if len(bootstrap_profiles) else (hst_profile - errors, hst_profile + errors))
		within = ((result["profile"] >= bootstrap_low) & (result["profile"] <= bootstrap_high) & fit_mask)
		metrics = {key: result[key] for key in ("chi2", "reduced_chi2", "weighted_rmse", "rmse",
			"aic", "bic", "n_data", "nominal_parameter_count", "shift_px", "baseline_b0",
			"baseline_b1_per_px", "success", "nfev")}
		metrics["profile_pixels_within_bootstrap_68pct"] = float(within.sum() / fit_mask.sum())
		metrics["q1_chi2"] = unit_weight_metrics["chi2"]
		metrics["q1_weighted_rmse"] = unit_weight_metrics["weighted_rmse"]
		metrics["q1_rmse"] = unit_weight_metrics["rmse"]
		metrics["chi2_improvement_from_vperp_fit"] = unit_weight_metrics["chi2"] - result["chi2"]
		metrics["vperp_bin_count"] = bin_count
		comparison.append(metrics)
		write_weight_table(case_dir / "w_vperp_r.csv", runs, radius, sampled_weights,
			effective_weights, velocity_bins, result, snapshot_counts)
		plot_profile_comparison(case_dir / "transverse_profile_comparison.png", across,
			hst_profile, errors, bootstrap_profiles, result["synthetic_profile"],
			result["baseline_profile"], result["profile"], unit_weight_model, fit_mask)
		np.savez_compressed(case_dir / "transverse_profiles.npz", across_px=across,
			observed_profile=hst_profile, profile_error=errors,
			baseline_corrected_observed=hst_profile - result["baseline_profile"],
			synthetic_dust_profile=result["synthetic_profile"],
			q1_synthetic_dust_profile=unit_weight_dust,
			q1_dust_plus_fitted_baseline=unit_weight_model,
			residual_baseline=result["baseline_profile"], combined_model=result["profile"],
			fit_mask=fit_mask)
		(case_dir / "fit_summary.json").write_text(json.dumps({
			"vperp_bin_count": bin_count, "metrics": metrics,
			"optimizer_message": result["message"],
			"baseline": {"order": result["baseline_order"], "b0": result["baseline_b0"],
				"b1_per_px": result["baseline_b1_per_px"]},
			"q1_reference": unit_weight_metrics,
			"vperp_edges_cm_s": velocity_bins["bin_edges"].tolist(),
			"vperp_medians_cm_s": velocity_bins["bin_medians"].tolist(),
		}, indent=2) + "\n")

	best = min(comparison, key=lambda item: item["bic"])
	best_count = best["vperp_bin_count"]
	best_result, best_bins, _ = results[best_count]
	if not args.skip_final_image:
		final_image = build_final_image(runs, simulation_dir, best_bins, x_edges, y_edges,
			effective_weights, best_result["q"], args.convolve_psf, args.psf_sigma_px)
		h5_path = output_dir / "I_fit_vperp_best.h5"
		with h5py.File(h5_path, "w") as handle:
			dataset = handle.create_dataset("intensity", data=final_image, compression="gzip", compression_opts=4)
			dataset.attrs["day_code"] = args.day_code
			dataset.attrs["vperp_bin_count"] = best_count
			dataset.attrs["residual_baseline_b0"] = best_result["baseline_b0"]
			dataset.attrs["residual_baseline_b1_per_px"] = best_result["baseline_b1_per_px"]
			dataset.attrs["residual_baseline_included_in_image"] = False
		common.image_fit.plot_fitted_image(final_image.copy(), pixel_km, -8,
			str(output_dir / "I_fit_vperp_best.png"))

	with (output_dir / "bin_count_comparison.csv").open("w", newline="") as handle:
		writer = csv.DictWriter(handle, fieldnames=comparison[0].keys())
		writer.writeheader()
		writer.writerows(comparison)
	plot_bin_count_comparison(output_dir / "bin_count_comparison.png", comparison)
	best_rmse = min(comparison, key=lambda item: item["weighted_rmse"])["vperp_bin_count"]
	summary = {
		"day_code": args.day_code, "fit_dir": str(args.fit_dir), "output_dir": str(output_dir),
		"run_numbers": {"start": args.size_start, "end": args.size_end, "step": args.size_step,
			"sampled_count": len(runs), "weight_aggregation": "nearest sampled run"},
		"tail_sampling": {"start_fraction": start_fraction, "end_fraction": args.tail_end_fraction,
			"along_pixel_count": len(along), "across_pixel_count": len(across),
			"fit_pixel_count": int(fit_mask.sum())},
		"bootstrap": {"samples": args.bootstrap_samples, "block_px": block_px,
			"detector_noise_floor": noise_std / np.sqrt(len(along))},
		"regularization": {"lambda_size": args.lambda_size, "lambda_velocity": args.lambda_velocity,
			"monotonic_vperp_weights": args.monotonic_weights,
			"slowest_bin_relative_weight": 1.0, "other_weight_lower_bound": 0.0},
		"baseline": {"order": args.baseline_order,
			"definition": "b0 + b1_per_px * transverse_distance_px",
			"fitted_jointly_for_each_vperp_model": True},
		"comparison": comparison, "selected_by_bic": best_count,
		"selected_by_training_weighted_rmse": best_rmse,
	}
	(output_dir / "transverse_profile_fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
	print(f"Best v_perp bin count by nominal BIC: {best_count}")
	print(f"Best v_perp bin count by training weighted RMSE: {best_rmse}")
	print(f"Outputs: {output_dir}")


if __name__ == "__main__":
	main()
