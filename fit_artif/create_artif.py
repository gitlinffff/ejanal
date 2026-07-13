import argparse
import datetime
import os
import pickle
import time

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import least_squares

from coordinates import position_dict, day_hstfile_mapping, r_sky_north
from render_synthetic import plot_fitted_image


def process_hst(hst_file, day_code, output_dir, plot_or_not=True):
	with fits.open(hst_file) as hdul:
		hst_data = hdul[0].data
		header = hdul[0].header

	orientat = header.get("ORIENTAT", "N/A")
	utc_mid = header.get("UTC-MID", "N/A")
	print(f"HST image metadata:\n orientation: {orientat}\n time: {utc_mid}", flush=True)

	hst_data[hst_data < 0] = 0
	hst_data[np.isnan(hst_data)] = 0
	log10_hst = np.log10(hst_data + 1e-20)

	r_didy_sys_bary = position_dict["Didy_sys_bary"][day_code]
	r_hubble = position_dict["Hubble"][day_code]
	target_distance = np.linalg.norm(r_didy_sys_bary - r_hubble)

	pixel_arcsec = 0.04
	pixel_fov = np.deg2rad(pixel_arcsec / 3600)
	pixel_km = 2 * target_distance * np.tan(pixel_fov / 2)

	ny, nx = hst_data.shape
	x_km = np.arange(nx + 1) * pixel_km
	y_km = np.arange(ny + 1) * pixel_km
	x_km = x_km - x_km[-1] / 2
	y_km = y_km - y_km[-1] / 2
	X, Y = np.meshgrid(x_km, y_km)

	if plot_or_not:
		plt.figure(figsize=(8, 8))
		pc = plt.pcolormesh(
			X,
			Y,
			log10_hst,
			cmap="cividis",
			shading="auto",
			vmin=-8,
			vmax=-2,
		)
		plt.xlabel("X Distance (km)")
		plt.ylabel("Y Distance (km)")
		plt.title(f"HST Image on {utc_mid}")
		plt.grid(True, linestyle="--", linewidth=0.1, color="red", alpha=0.7)
		plt.gca().set_aspect("equal", adjustable="box")
		cbar = plt.colorbar(pc, orientation="horizontal", pad=0.07, shrink=0.6, aspect=30)
		cbar.set_label(r"$\log_{10}$(Brightness) [$W m^{-2} \mu m^{-1} sr^{-1}$]")
		plt.tight_layout()
		plt.savefig(
			os.path.join(output_dir, f"hst_image_{day_code}.png"),
			dpi=300,
			bbox_inches="tight",
			pad_inches=0.1,
		)
		plt.close()

	return hst_data, log10_hst, x_km, y_km, pixel_km


def process_simu_intensity(simu_data_dir, run_numbers, x_km, y_km):
	au = 1.495978707e11
	pixel_arcsec = 0.04
	pixel_fov = np.deg2rad(pixel_arcsec / 3600)

	xedges = x_km * 1e3
	yedges = y_km * 1e3

	irrad_maps = []
	rlist = []
	np_list = []

	for run_idx in run_numbers:
		file = os.path.join(simu_data_dir, f"{run_idx:03d}_snapshots.pkl")
		with open(file, "rb") as f:
			data = pickle.load(f)
			p_t = data["p_t"][0]
			radius_dust = data["radius_dust"]
			day = data["day"][0]
			print(f"using data {file}  day={day}")

		r_earth = p_t[3, 1:4]
		r_dust = p_t[4:, 1:4]
		r_sun = p_t[2, 1:4]

		r_dust2earth = r_earth - r_dust
		r_dust2sun = r_sun - r_dust
		d_pc = np.linalg.norm(r_dust2earth, axis=1)
		d_ps = np.linalg.norm(r_dust2sun, axis=1)

		omega = 0.15
		cos_alpha = np.einsum("ij,ij->i", r_dust2sun, r_dust2earth) / (d_pc * d_ps)
		alpha = np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))
		m_10 = 5 * np.log10(1329 / (2e-3 * radius_dust * np.sqrt(omega)))
		vm = m_10 + 5 * np.log10(d_pc * d_ps / au**2) + 0.013 * alpha

		e_vega = 3.44e-8
		e_radio = e_vega * 10 ** ((0.03 - vm) / 2.5)

		l1 = np.cross(r_sky_north, r_earth)
		l2 = np.cross(r_earth, l1)
		l1 = l1 / np.linalg.norm(l1)
		l2 = l2 / np.linalg.norm(l2)

		x_proj = r_dust @ l1
		y_proj = r_dust @ l2

		irrad_map, _, _ = np.histogram2d(
			x_proj,
			y_proj,
			bins=[xedges, yedges],
			weights=e_radio,
			density=False,
		)
		irrad_map = irrad_map.T

		e_filter = 2.7554e-8
		irrad_map *= e_filter / e_vega / pixel_fov**2

		irrad_maps.append(irrad_map)
		rlist.append(radius_dust)
		np_list.append(len(r_dust))

	maps = np.stack(irrad_maps, axis=0)
	return (
		maps,
		np.array(rlist, dtype=float),
		np.array(np_list, dtype=float),
	)


def make_piecewise_template(radii, kappa_small, kappa_large, transition_radius_m):
	radii = np.asarray(radii, dtype=float)
	if np.any(radii <= 0):
		raise ValueError("All radii must be positive.")
	if transition_radius_m <= 0:
		raise ValueError("transition_radius_m must be positive.")

	template = np.empty_like(radii, dtype=float)
	small_mask = radii <= transition_radius_m
	template[small_mask] = (radii[small_mask] / transition_radius_m) ** kappa_small
	template[~small_mask] = (radii[~small_mask] / transition_radius_m) ** kappa_large
	return template


def summarize_array(data, prefix):
	finite = data[np.isfinite(data)]
	negative_pixels = int((np.isfinite(data) & (data < 0.0)).sum())
	row = {
		f"{prefix}_total_pixels": int(data.size),
		f"{prefix}_finite_pixels": int(finite.size),
		f"{prefix}_nan_pixels": int(np.isnan(data).sum()),
		f"{prefix}_posinf_pixels": int(np.isposinf(data).sum()),
		f"{prefix}_neginf_pixels": int(np.isneginf(data).sum()),
		f"{prefix}_negative_pixels": negative_pixels,
		f"{prefix}_negative_fraction": negative_pixels / data.size if data.size else np.nan,
	}
	if finite.size == 0:
		row.update({
			f"{prefix}_min": np.nan,
			f"{prefix}_max": np.nan,
			f"{prefix}_mean": np.nan,
			f"{prefix}_median": np.nan,
			f"{prefix}_std": np.nan,
		})
	else:
		row.update({
			f"{prefix}_min": float(np.min(finite)),
			f"{prefix}_max": float(np.max(finite)),
			f"{prefix}_mean": float(np.mean(finite)),
			f"{prefix}_median": float(np.median(finite)),
			f"{prefix}_std": float(np.std(finite)),
		})
	return row


def extract_background_noise(reference_hst_path, clip_sigma=3.0):
	"""Estimate background level robustly and return centered noise samples."""
	with fits.open(reference_hst_path) as hdul:
		reference_data = np.asarray(hdul[0].data, dtype=float)

	finite_data = reference_data[np.isfinite(reference_data)]
	if finite_data.size == 0:
		raise ValueError(f"No finite pixels found in reference HST image: {reference_hst_path}")

	background_level = float(np.median(finite_data))
	mad = float(np.median(np.abs(finite_data - background_level)))
	robust_sigma = float(1.4826 * mad)
	if robust_sigma == 0.0:
		background_mask = np.isfinite(reference_data)
	else:
		background_mask = np.isfinite(reference_data) & (np.abs(reference_data - background_level) <= clip_sigma * robust_sigma)

	noise_samples = reference_data[background_mask] - background_level
	noise_samples = noise_samples[np.isfinite(noise_samples)]
	if noise_samples.size == 0:
		raise ValueError(f"Unable to extract background-noise samples from {reference_hst_path}")

	stats = {
		"background_level": background_level,
		"mad": mad,
		"robust_sigma": robust_sigma,
		"clip_sigma": float(clip_sigma),
		"background_mask": background_mask,
		"background_region_pixels": int(background_mask.sum()),
		"noise_sample_mean": float(np.mean(noise_samples)),
		"noise_sample_std": float(np.std(noise_samples)),
		"noise_sample_min": float(np.min(noise_samples)),
		"noise_sample_max": float(np.max(noise_samples)),
	}
	stats.update(summarize_array(reference_data, "noise_reference_hst"))
	return stats, noise_samples


def make_background_noise_map(noise_samples, background_level, target_shape, noise_scale=1.0, rng_seed=0):
	if noise_scale < 0.0:
		raise ValueError("noise_scale must >= 0.0")
	rng = np.random.default_rng(rng_seed)
	sampled_noise = rng.choice(noise_samples, size=int(np.prod(target_shape)), replace=True).reshape(target_shape)
	return background_level + noise_scale * sampled_noise


def write_artificial_summary(output_dir, input_summary, image_rows):
	summary_csv = os.path.join(output_dir, "artificial_image_noise_summary.csv")
	pd.DataFrame(image_rows).to_csv(summary_csv, index=False)

	summary_txt = os.path.join(output_dir, "fit_summary.txt")
	with open(summary_txt, "w", encoding="ascii") as f:
		f.write("Input parameters and paths\n")
		for key, value in input_summary.items():
			f.write(f"{key}={value}\n")

		f.write("\nFinal artificial image noise levels\n")
		for row in image_rows:
			f.write(
				"scale_label={scale_label} "
				"noise_multiplier={noise_multiplier:.8e} "
				"requested_noise_scale={requested_noise_scale:.8e} "
				"expected_noise_std={expected_noise_std:.8e} "
				"applied_background_mean={applied_background_mean:.8e} "
				"applied_noise_std={applied_noise_std:.8e} "
				"image_mean={image_mean:.8e} "
				"image_std={image_std:.8e} "
				"image_negative_pixels={image_negative_pixels} "
				"image_negative_fraction={image_negative_fraction:.8e}\n".format(**row)
			)

	return summary_csv, summary_txt


def build_input_summary(args, paths, run_label, output_dir, scale, scale_error, hst_data, radii, particle_counts, background_stats):
	summary = {
		"created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
		"day_code": args.day_code,
		"start": args.start,
		"stop": args.stop,
		"step": args.step,
		"run_label": run_label,
		"output_dir": output_dir,
		"hst_path": paths["hst_path"],
		"simu_data_dir": paths["simu_data_dir"],
		"roi_path": paths["roi_path"],
		"kappa_small": args.kappa_small,
		"kappa_large": args.kappa_large,
		"transition_radius_mm": args.transition_radius_mm,
		"fit_scale": f"{scale:.8e}",
		"fit_scale_error": f"{scale_error:.8e}",
		"noise_reference_hst": build_noise_reference_path(args.noise_reference_hst),
		"noise_scale_argument": f"{args.noise_scale:.8e}",
		"noise_seed": args.noise_seed,
		"noise_clip_sigma": args.noise_clip_sigma,
		"n_radii": len(radii),
		"radius_min_m": f"{np.min(radii):.8e}",
		"radius_max_m": f"{np.max(radii):.8e}",
		"particle_count_sum": f"{np.sum(particle_counts):.8e}",
	}
	summary.update(summarize_array(hst_data, "input_hst"))
	for key, value in background_stats.items():
		summary[f"background_{key}"] = value
	return summary


def residuals(scale, i_models, i_obs, template_weights):
	effective_weights = scale[0] * template_weights
	i_fit = i_models @ effective_weights
	epsilon = 1e-20
	return np.log10(i_obs + epsilon) - np.log10(i_fit + epsilon)


def fit_weight(simu, obsr, polygon_mask_1d, template_weights):
	n_basis = np.shape(simu)[-1]
	fit_input_x = simu.reshape(-1, n_basis)
	fit_input_y = obsr.flatten()

	meaningful_signal_mask = np.log10(fit_input_y + 1e-20) > -20.0

	if polygon_mask_1d.shape != meaningful_signal_mask.shape:
		print("Error: Polygon mask shape mismatch. Using only meaningful signal mask.")
		combined_mask = meaningful_signal_mask
	else:
		combined_mask = meaningful_signal_mask & polygon_mask_1d

	fit_input_y_filtered = fit_input_y[combined_mask]
	fit_input_x_filtered = fit_input_x[combined_mask, :]

	sim_min = np.min(fit_input_x_filtered)
	sim_max = np.max(fit_input_x_filtered)
	hst_min = np.min(fit_input_y_filtered)
	hst_max = np.max(fit_input_y_filtered)
	print(
		f"{'':<20} {'min':>15} {'max':>15} \n",
		f"{'-' * 55} \n",
		f"{'Simulation':<20} {sim_min:>15.2e} {sim_max:>15.2e} \n",
		f"{'HST Observation':<20} {hst_min:>15.2e} {hst_max:>15.2e}",
		flush=True,
	)

	initial_scale = np.array([1.0], dtype=float)
	result = least_squares(
		residuals,
		initial_scale,
		bounds=(np.array([0.0]), np.array([np.inf])),
		args=(fit_input_x_filtered, fit_input_y_filtered, template_weights),
		verbose=1,
	)

	best_scale = result.x[0]
	final_weights = best_scale * template_weights

	jacobian = result.jac
	resid = result.fun
	m = fit_input_y_filtered.size
	n = initial_scale.size
	dof = m - n
	if dof > 0:
		r_variance = np.sum(resid**2) / dof
		try:
			j_t_j_inv = np.linalg.pinv(jacobian.T @ jacobian)
			covariance = r_variance * j_t_j_inv
			scale_error = float(np.sqrt(np.diag(covariance))[0])
		except np.linalg.LinAlgError:
			print("Warning: Cannot calculate covariance matrix. J^T J is singular.", flush=True)
			scale_error = np.nan
	else:
		scale_error = np.nan

	weight_errors = np.abs(template_weights) * scale_error
	i_fit = (fit_input_x @ final_weights).reshape(np.shape(simu)[:2])
	return best_scale, scale_error, final_weights, weight_errors, i_fit


def plot_w_r(radius, weights, errors, output_dir, transition_radius_m):
	plt.figure(figsize=(8, 6))
	plt.errorbar(
		radius,
		weights,
		yerr=errors,
		fmt="bo",
		ms=4,
		capsize=3,
		alpha=0.4,
		label="Constrained Weights",
	)
	plt.axvline(transition_radius_m, color="r", linestyle="--", linewidth=1.0, label="Transition radius")
	plt.xlabel("Particle Radius (m)")
	plt.ylabel("Fitted Weights")
	plt.title("Weights vs. Radius")
	plt.legend(fontsize=13)
	plt.grid(True, which="both", ls="--", linewidth=0.5)
	plt.xscale("log")
	plt.yscale("log")
	plt.savefig(os.path.join(output_dir, "w_r.png"), dpi=150, bbox_inches="tight", pad_inches=0.1)
	plt.close()


def save_array_to_h5(file_path, data_name, data):
	start_time = time.time()
	with h5py.File(file_path, "w") as f:
		f.create_dataset(
			data_name,
			data=data,
			compression="gzip",
			compression_opts=4,
		)
	end_time = time.time()
	print(f"{file_path} Save successful in {end_time - start_time:.4f} seconds.", flush=True)


def build_default_paths(day_code, output_root, roi_path, hst_path, simu_data_dir):
	default_hst = os.path.join("/Users/linfel/didymos/hst_raw_JianyangLi", day_hstfile_mapping[day_code])
	default_simu = f"/Users/linfel/didymos/data_high_longterm_snapshot_data/{day_code}_interp"
	default_roi = f"/Users/linfel/didymos/longterm_anal/{day_code}/clip_hst_NuclRm_1dmask.npy"
	default_output = f"/Users/linfel/didymos/test_tail_extraction/{day_code}_artif_Noise_BGfixed_2"

	return {
		"hst_path": hst_path or default_hst,
		"simu_data_dir": simu_data_dir or default_simu,
		"roi_path": roi_path or default_roi,
		"output_root": output_root or default_output,
	}


def build_noise_reference_path(noise_reference_hst):
	return noise_reference_hst or "/Users/linfel/didymos/hst_raw_JianyangLi/16674/stack_31_long.fits"


def run_constrained_fit(args):
	paths = build_default_paths(
		day_code=args.day_code,
		output_root=args.output_root,
		roi_path=args.roi_path,
		hst_path=args.hst_path,
		simu_data_dir=args.simu_data_dir,
	)

	run_numbers = range(args.start, args.stop + 1, args.step)
	run_label = f"{args.day_code}_{args.start}-{args.stop}_step{args.step}"
	if args.remark:
		run_label = f"{run_label}_{args.remark}"

	output_dir = os.path.join(paths["output_root"], run_label)
	os.makedirs(output_dir, exist_ok=True)

	print(
		f"\n{'=' * 42}\nRunning {args.day_code}     {args.start}--{args.stop}     step={args.step}\n{'=' * 42}",
		flush=True,
	)
	hst_data, _, x_km, y_km, pixel_km = process_hst(paths["hst_path"], args.day_code, output_dir, True)

	maps_radius_first, radii, particle_counts = process_simu_intensity(
		paths["simu_data_dir"],
		run_numbers,
		x_km,
		y_km,
	)

	roi_flat = np.load(paths["roi_path"])
	print(f"ROI file: {paths['roi_path']}", flush=True)

	template_weights = make_piecewise_template(
		radii=radii,
		kappa_small=args.kappa_small,
		kappa_large=args.kappa_large,
		transition_radius_m=args.transition_radius_mm * 1e-3,
	)
	sim_stack = np.moveaxis(maps_radius_first, 0, -1)
	scale, scale_error, weights, weight_errors, i_fit = fit_weight(
		sim_stack,
		hst_data,
		roi_flat,
		template_weights,
	)

	np.savetxt(
		os.path.join(output_dir, "w_r.csv"),
		np.array(
			[
				radii,
				weights,
				weight_errors,
				particle_counts,
				template_weights,
			]
		).T,
		fmt="%.8e",
		delimiter=",",
		header="radius,weights,errors,Np,template_weight",
		comments="",
	)

	noise_reference_hst = build_noise_reference_path(args.noise_reference_hst)
	background_stats, noise_samples = extract_background_noise(noise_reference_hst, args.noise_clip_sigma)
	input_summary = build_input_summary(
		args=args,
		paths=paths,
		run_label=run_label,
		output_dir=output_dir,
		scale=scale,
		scale_error=scale_error,
		hst_data=hst_data,
		radii=radii,
		particle_counts=particle_counts,
		background_stats=background_stats,
	)

	# Produce 6 different background noise levels
	image_summary_rows = []
	for scale_idx, noise_multiplier in enumerate(np.linspace(0.0, 5.0, 6)):
		noise_scale = noise_multiplier * args.noise_scale
		noise_map = make_background_noise_map(
			noise_samples=noise_samples,
			background_level=background_stats["background_level"],
			target_shape=i_fit.shape,
			noise_scale=noise_scale,
			rng_seed=args.noise_seed,
		)
		i_fit_noisy = i_fit + noise_map
		scale_label = f"scale{scale_idx}"

		save_array_to_h5(os.path.join(output_dir, f"I_artif_{scale_label}.h5"), "intensity", i_fit_noisy)
		plot_fitted_image(
			i_fit_noisy,
			pixel_km,
			-8,
			os.path.join(output_dir, f"artif_image_{scale_label}.png"),
		)

		applied_noise = noise_map - background_stats["background_level"]
		row = {
			"scale_label": scale_label,
			"noise_multiplier": float(noise_multiplier),
			"noise_scale_argument": float(args.noise_scale),
			"requested_noise_scale": float(noise_scale),
			"reference_background_level": background_stats["background_level"],
			"reference_noise_sample_mean": background_stats["noise_sample_mean"],
			"reference_noise_sample_std": background_stats["noise_sample_std"],
			"reference_robust_sigma": background_stats["robust_sigma"],
			"expected_noise_std": float(noise_scale * background_stats["noise_sample_std"]),
			"background_level": background_stats["background_level"],
			"applied_background_mean": float(np.mean(noise_map)),
			"applied_background_median": float(np.median(noise_map)),
			"applied_background_std": float(np.std(noise_map)),
			"applied_noise_mean": float(np.mean(applied_noise)),
			"applied_noise_std": float(np.std(applied_noise)),
			"applied_noise_min": float(np.min(applied_noise)),
			"applied_noise_max": float(np.max(applied_noise)),
		}
		row.update(summarize_array(i_fit_noisy, "image"))
		image_summary_rows.append(row)

	summary_csv, summary_txt = write_artificial_summary(output_dir, input_summary, image_summary_rows)
	print(f"Artificial image noise summary CSV: {summary_csv}", flush=True)
	print(f"Fit summary TXT: {summary_txt}", flush=True)

	plot_w_r(radii, weights, weight_errors, output_dir, args.transition_radius_mm * 1e-3)


def parse_args():
	parser = argparse.ArgumentParser(
		description="Fit HST image with a constrained broken-power-law weight template.",
	)
	parser.add_argument("--day-code", required=True)
	parser.add_argument("--start", type=int, required=True)
	parser.add_argument("--stop", type=int, required=True)
	parser.add_argument("--step", type=int, default=1)
	parser.add_argument("--kappa-small", type=float, required=True)
	parser.add_argument("--kappa-large", type=float, required=True)
	parser.add_argument("--transition-radius-mm", type=float, required=True)
	parser.add_argument("--output-root")
	parser.add_argument("--roi-path")
	parser.add_argument("--hst-path")
	parser.add_argument("--simu-data-dir")
	parser.add_argument("--noise-reference-hst")
	parser.add_argument("--noise-scale", type=float, default=1.0)
	parser.add_argument("--noise-seed", type=int, default=0)
	parser.add_argument("--noise-clip-sigma", type=float, default=3.0)
	parser.add_argument("--remark", default="")
	return parser.parse_args()


if __name__ == "__main__":
	run_constrained_fit(parse_args())
