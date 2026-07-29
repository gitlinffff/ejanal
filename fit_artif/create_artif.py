import argparse
import datetime
import os
import pickle
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.optimize import least_squares

from background_noise_iterate import find_nucleus, method1_learn_background_noise
from coordinates import position_dict, day_hstfile_mapping, r_sky_north
from render_synthetic import plot_fitted_image


def process_hst(hst_file, day_code, output_dir, plot_or_not=True):
	with fits.open(hst_file) as hdul:
		if hdul[0].data is None or hdul[0].data.ndim != 2:
			raise ValueError(f"Expected a 2D primary image in {hst_file}")
		hst_data = np.asarray(hdul[0].data, dtype=float).copy()
		header = hdul[0].header.copy()
		hdu_count = len(hdul)
		primary_dtype = str(hdul[0].data.dtype)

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

	observation_info = {
		"file_path": hst_file,
		"hdu_count": hdu_count,
		"primary_shape": hst_data.shape,
		"primary_dtype": primary_dtype,
		"orientat": orientat,
		"utc_mid": utc_mid,
		"pixel_km": float(pixel_km),
	}
	return hst_data, log10_hst, x_km, y_km, pixel_km, observation_info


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


def make_background_noise_map(
	noise_samples,
	background_level,
	noise_std,
	target_shape,
	noise_model="gaus",
	noise_scale=1.0,
	rng_seed=0,
):
	if noise_scale < 0.0:
		raise ValueError("noise_scale must be >= 0.0")
	if noise_std < 0.0:
		raise ValueError("noise_std must be >= 0.0")
	if noise_model not in {"gaus", "rawsample"}:
		raise ValueError("noise_model must be 'gaus' or 'rawsample'")

	rng = np.random.default_rng(rng_seed)
	if noise_model == "gaus":
		sampled_noise = rng.normal(0.0, noise_std, size=target_shape)
	else:
		sampled_noise = rng.choice(noise_samples, size=target_shape, replace=True)
	return background_level + noise_scale * sampled_noise


def make_artificial_nucleus(
	reference_data,
	signal_mask,
	background_level,
	central_fraction=0.5,
	sigma_scale=1.0,
	truncation_sigma=2.0,
):
	"""Build a peak-matched circular Gaussian nucleus from a reference image."""
	reference_data = np.asarray(reference_data, dtype=float)
	signal_mask = np.asarray(signal_mask, dtype=bool)
	if reference_data.ndim != 2 or signal_mask.shape != reference_data.shape:
		raise ValueError("reference_data and signal_mask must be matching 2D arrays")
	if sigma_scale <= 0.0:
		raise ValueError("sigma_scale must be > 0.0")
	if truncation_sigma <= 0.0:
		raise ValueError("truncation_sigma must be > 0.0")

	nucleus_y, nucleus_x, core_radius = find_nucleus(signal_mask, central_fraction)
	gaussian_sigma = sigma_scale * core_radius
	nucleus_radius = truncation_sigma * gaussian_sigma
	y_idx, x_idx = np.indices(reference_data.shape)
	radius_squared = (y_idx - nucleus_y) ** 2 + (x_idx - nucleus_x) ** 2
	nucleus_region = radius_squared <= nucleus_radius**2

	reference_center_intensity = float(reference_data[nucleus_y, nucleus_x])
	background_subtracted_peak = reference_center_intensity - float(background_level)
	if not np.isfinite(background_subtracted_peak) or background_subtracted_peak <= 0.0:
		raise ValueError("The nucleus center must be finite and brighter than the background")

	# This is deliberately a basic symmetric approximation. The detected core
	# radius sets the width scale, while sigma_scale adjusts the Gaussian width.
	# The peak is fixed by the background-subtracted reference center intensity.
	kernel = np.exp(-0.5 * radius_squared / gaussian_sigma**2) * nucleus_region
	nucleus_layer = background_subtracted_peak * kernel
	metadata = {
		"model": "circular_gaussian_hard_truncated",
		"central_search_fraction": float(central_fraction),
		"sigma_scale": float(sigma_scale),
		"truncation_sigma": float(truncation_sigma),
		"nucleus_y_px": nucleus_y,
		"nucleus_x_px": nucleus_x,
		"nucleus_core_radius_px": core_radius,
		"nucleus_radius_px": nucleus_radius,
		"gaussian_sigma_px": gaussian_sigma,
		"support_pixels": int(nucleus_region.sum()),
		"reference_background_level": float(background_level),
		"reference_center_intensity": reference_center_intensity,
		"background_subtracted_peak": background_subtracted_peak,
		"generated_flux": float(nucleus_layer.sum()),
		"generated_peak": float(nucleus_layer.max()),
	}
	return nucleus_layer, metadata


def format_summary_value(value):
	if isinstance(value, (float, np.floating)):
		return f"{value:.8e}" if np.isfinite(value) else str(value)
	if isinstance(value, np.ndarray):
		return f"array(shape={value.shape}, dtype={value.dtype})"
	if isinstance(value, (tuple, list)):
		return str(tuple(value))
	return str(value)


def write_summary_section(handle, title, values):
	handle.write(f"\n{title}\n{'-' * len(title)}\n")
	key_width = max((len(key) for key in values), default=0)
	for key, value in values.items():
		handle.write(f"{key:<{key_width}} : {format_summary_value(value)}\n")


def write_artificial_summary(output_dir, summary_sections, image_rows):
	summary_csv = os.path.join(output_dir, "artificial_image_noise_summary.csv")
	pd.DataFrame(image_rows).to_csv(summary_csv, index=False)

	summary_txt = os.path.join(output_dir, "fit_summary.txt")
	with open(summary_txt, "w", encoding="utf-8") as f:
		f.write("Artificial Image Synthesis Summary\n")
		f.write("==================================\n")
		for title, values in summary_sections.items():
			write_summary_section(f, title, values)

		f.write("\nApplied Background and Noise\n")
		f.write("----------------------------\n")
		for row in image_rows:
			f.write(f"\n[{row['scale_label']}]\n")
			for key in (
				"noise_model",
				"noise_multiplier",
				"requested_noise_scale",
				"background_level",
				"applied_background_mean",
				"applied_background_median",
				"expected_noise_std",
				"applied_noise_mean",
				"applied_noise_std",
				"image_mean",
				"image_std",
				"image_negative_pixels",
				"image_negative_fraction",
				"output_file",
			):
				f.write(f"{key:<27} : {format_summary_value(row[key])}\n")

	return summary_csv, summary_txt


def build_summary_sections(
	args,
	paths,
	run_label,
	output_dir,
	observation_info,
	hst_data,
	radii,
	particle_counts,
	roi_info,
	scale,
	scale_error,
	background_stats,
	nucleus_metadata,
	output_files,
):
	observation_stats = {
		key.removeprefix("input_hst_"): value
		for key, value in summarize_array(hst_data, "input_hst").items()
	}
	background_summary = {
		key: value
		for key, value in background_stats.items()
		if key not in {"mask", "signal_mask", "noise_samples", "iteration_history"}
	}
	return {
		"Run Settings": {
			"created_at": datetime.datetime.now().isoformat(timespec="seconds"),
			"script": os.path.abspath(__file__),
			"day_code": args.day_code,
			"start": args.start,
			"stop": args.stop,
			"step": args.step,
			"run_label": run_label,
			"remark": args.remark or "N/A",
			"artif_save_format": args.artif_save_format,
		},
		"Observation Input": observation_info,
		"Processed Observation Array": observation_stats,
		"Simulation Input": {
			"simu_data_dir": paths["simu_data_dir"],
			"run_numbers": f"{args.start}:{args.stop}:{args.step}",
			"basis_count": len(radii),
			"radius_min_m": float(np.min(radii)),
			"radius_max_m": float(np.max(radii)),
			"particle_count_sum": float(np.sum(particle_counts)),
		},
		"ROI": {
			"roi_path": paths["roi_path"],
			**roi_info,
		},
		"Weight Model and Fit": {
			"model": "continuous_piecewise_power_law",
			"kappa_small": args.kappa_small,
			"kappa_large": args.kappa_large,
			"transition_radius_m": args.transition_radius_mm * 1e-3,
			"fit_scale": scale,
			"fit_scale_error": scale_error,
		},
		"Noise and Nucleus Reference": {
			"reference_hst": paths["noise_nucleus_ref"],
			"noise_model": args.noise_model,
			"noise_scale_argument": args.noise_scale,
			"noise_seed": args.noise_seed,
			"noise_clip_sigma": args.noise_clip_sigma,
			"noise_max_iterations": args.noise_max_iterations,
			"noise_convergence_tol": args.noise_convergence_tol,
			**background_summary,
		},
		"Artificial Nucleus": nucleus_metadata,
		"Outputs": {
			"output_dir": output_dir,
			**output_files,
		},
	}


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
		raise ValueError(
			"ROI shape mismatch: "
			f"expected {meaningful_signal_mask.shape}, got {polygon_mask_1d.shape}"
		)
	combined_mask = meaningful_signal_mask & polygon_mask_1d
	if not combined_mask.any():
		raise ValueError("No pixels remain after applying the signal and ROI masks")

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
	with h5py.File(file_path, "w") as f:
		f.create_dataset(
			data_name,
			data=data,
			compression="gzip",
			compression_opts=4,
		)
	return file_path


def save_array_to_fits(file_path, data, metadata):
	header = fits.Header()
	header["DAYCODE"] = (metadata["day_code"], "Observation epoch")
	header["RUNSTART"] = (metadata["start"], "First simulation run")
	header["RUNSTOP"] = (metadata["stop"], "Last simulation run")
	header["RUNSTEP"] = (metadata["step"], "Simulation run step")
	header["KAPSMALL"] = (metadata["kappa_small"], "Small-radius power index")
	header["KAPLARGE"] = (metadata["kappa_large"], "Large-radius power index")
	header["TRNRADM"] = (metadata["transition_radius_m"], "Transition radius [m]")
	header["BKGLEVEL"] = (metadata["background_level"], "Applied background level")
	header["NOISESTD"] = (metadata["noise_std"], "Applied noise standard deviation")
	header["NOISEMOD"] = (metadata["noise_model"], "Background-noise model")
	header["NUCXPIX"] = (metadata["nucleus_x_px"], "Artificial nucleus x pixel")
	header["NUCYPIX"] = (metadata["nucleus_y_px"], "Artificial nucleus y pixel")
	header["NUCRPIX"] = (metadata["nucleus_radius_px"], "Artificial nucleus radius [pix]")
	header["NUCSPIX"] = (metadata["nucleus_sigma_px"], "Gaussian nucleus sigma [pix]")
	header["NUCSCALE"] = (metadata["nucleus_sigma_scale"], "Gaussian sigma/core-radius ratio")
	header["NUCTRSIG"] = (metadata["nucleus_truncation_sigma"], "Nucleus hard cutoff [sigma]")
	header["NUCPEAK"] = (metadata["nucleus_peak"], "Background-subtracted nucleus peak")
	header["NUCFLUX"] = (metadata["nucleus_flux"], "Artificial nucleus summed intensity")
	header["SCLABEL"] = (metadata["scale_label"], "Artificial-image scale label")

	fits.PrimaryHDU(data=np.asarray(data), header=header).writeto(file_path, overwrite=True)
	return file_path


def save_artificial_image(output_dir, scale_label, data, save_format, metadata):
	if save_format == "h5":
		path = os.path.join(output_dir, f"I_artif_{scale_label}.h5")
		return save_array_to_h5(path, "intensity", data)
	if save_format == "fits":
		path = os.path.join(output_dir, f"I_artif_{scale_label}.fits")
		return save_array_to_fits(path, data, metadata)
	raise ValueError(f"Unsupported artificial-image format: {save_format}")


def build_default_paths(day_code, output_root, roi_path, hst_path, simu_data_dir):
	default_hst = os.path.join("/Users/linfel/didymos/hst_raw_JianyangLi", day_hstfile_mapping[day_code])
	default_simu = f"/Users/linfel/didymos/data_high_longterm_snapshot_data/{day_code}_interp"
	default_roi = f"/Users/linfel/didymos/longterm_anal/{day_code}/mask_polyclip/clip_hst_NuclRm_1dmask.npy"
	default_output = f"/Users/linfel/didymos/test_tail_extraction/{day_code}_artif_Noise_BGfixed_5"

	return {
		"hst_path": hst_path or default_hst,
		"simu_data_dir": simu_data_dir or default_simu,
		"roi_path": roi_path or default_roi,
		"output_root": output_root or default_output,
	}


def resolve_noise_nucleus_reference(noise_nucleus_ref, hst_path):
	"""Resolve the optional shared reference, falling back to the HST input."""
	return os.path.abspath(os.path.expanduser(noise_nucleus_ref or hst_path))


def run_constrained_fit(args):
	paths = build_default_paths(
		day_code=args.day_code,
		output_root=args.output_root,
		roi_path=args.roi_path,
		hst_path=args.hst_path,
		simu_data_dir=args.simu_data_dir,
	)
	paths["noise_nucleus_ref"] = resolve_noise_nucleus_reference(
		args.noise_nucleus_ref,
		paths["hst_path"],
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
	hst_data, _, x_km, y_km, pixel_km, observation_info = process_hst(
		paths["hst_path"],
		args.day_code,
		output_dir,
		True,
	)

	reference_hst = paths["noise_nucleus_ref"]
	with fits.open(reference_hst) as hdul:
		reference_data = np.asarray(hdul[0].data, dtype=float)
	if reference_data.shape != hst_data.shape:
		raise ValueError(
			"The shared noise/nucleus reference must match the HST image shape: "
			f"{reference_data.shape} != {hst_data.shape}"
		)
	background_stats = method1_learn_background_noise(
		reference_hst,
		reference_data,
		args.noise_clip_sigma,
		max_iterations=args.noise_max_iterations,
		convergence_tol=args.noise_convergence_tol,
	)
	background_stats.update(summarize_array(reference_data, "noise_nucleus_reference"))
	nucleus_layer, nucleus_metadata = make_artificial_nucleus(
		reference_data,
		background_stats["signal_mask"],
		background_stats["background_level"],
		central_fraction=args.nucleus_search_fraction,
		sigma_scale=args.nucleus_sigma_scale,
		truncation_sigma=args.nucleus_truncation_sigma,
	)
	nucleus_metadata.update({
		"reference_hst": reference_hst,
		"detection_method": background_stats["method"],
		"detection_iterations": background_stats["iterations"],
		"detection_signal_threshold": background_stats["signal_threshold"],
	})
	nucleus_array_path = os.path.join(output_dir, "artificial_nucleus.npy")
	nucleus_plot_path = os.path.join(output_dir, "artificial_nucleus.png")
	np.save(nucleus_array_path, nucleus_layer)
	plot_fitted_image(nucleus_layer.copy(), pixel_km, -8, nucleus_plot_path)
	noise_samples = background_stats["noise_samples"]

	maps_radius_first, radii, particle_counts = process_simu_intensity(
		paths["simu_data_dir"],
		run_numbers,
		x_km,
		y_km,
	)

	roi = np.load(paths["roi_path"])
	if roi.ndim == 2:
		roi_flat = roi.ravel()
	elif roi.ndim == 1:
		roi_flat = roi
	else:
		raise ValueError(f"ROI must be 1D or 2D, got shape {roi.shape}")
	roi_flat = roi_flat.astype(bool, copy=False)
	roi_info = {
		"original_shape": roi.shape,
		"flat_shape": roi_flat.shape,
		"selected_pixels": int(roi_flat.sum()),
		"selected_fraction": float(roi_flat.mean()),
	}
	print(
		f"ROI file: {paths['roi_path']}  shape={roi.shape}  "
		f"selected={roi_info['selected_pixels']}",
		flush=True,
	)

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

	weights_csv = os.path.join(output_dir, "w_r.csv")
	np.savetxt(
		weights_csv,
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

	# Produce 6 different background noise levels
	image_summary_rows = []
	artificial_output_paths = {}
	for scale_idx, noise_multiplier in enumerate(np.linspace(0.0, 2.0, 3)):
		noise_scale = noise_multiplier * args.noise_scale
		noise_map = make_background_noise_map(
			noise_samples=noise_samples,
			background_level=background_stats["background_level"],
			noise_std=background_stats["noise_std"],
			target_shape=i_fit.shape,
			noise_model=args.noise_model,
			noise_scale=noise_scale,
			rng_seed=args.noise_seed,
		)
		i_fit_noisy = i_fit + nucleus_layer + noise_map
		scale_label = f"scale{scale_idx}"
		applied_noise = noise_map - background_stats["background_level"]
		applied_noise_std = float(np.std(applied_noise))

		image_metadata = {
			"day_code": args.day_code,
			"start": args.start,
			"stop": args.stop,
			"step": args.step,
			"kappa_small": args.kappa_small,
			"kappa_large": args.kappa_large,
			"transition_radius_m": args.transition_radius_mm * 1e-3,
			"background_level": background_stats["background_level"],
			"noise_std": applied_noise_std,
			"scale_label": scale_label,
			"noise_model": args.noise_model,
			"nucleus_x_px": nucleus_metadata["nucleus_x_px"],
			"nucleus_y_px": nucleus_metadata["nucleus_y_px"],
			"nucleus_radius_px": nucleus_metadata["nucleus_radius_px"],
			"nucleus_sigma_px": nucleus_metadata["gaussian_sigma_px"],
			"nucleus_sigma_scale": nucleus_metadata["sigma_scale"],
			"nucleus_truncation_sigma": nucleus_metadata["truncation_sigma"],
			"nucleus_peak": nucleus_metadata["generated_peak"],
			"nucleus_flux": nucleus_metadata["generated_flux"],
		}
		artificial_image_path = save_artificial_image(
			output_dir,
			scale_label,
			i_fit_noisy,
			args.artif_save_format,
			image_metadata,
		)
		artificial_plot_path = os.path.join(output_dir, f"artif_image_{scale_label}.png")
		plot_fitted_image(
			i_fit_noisy.copy(),
			pixel_km,
			-8,
			artificial_plot_path,
		)
		artificial_output_paths[f"artificial_image_{scale_label}"] = artificial_image_path
		artificial_output_paths[f"artificial_plot_{scale_label}"] = artificial_plot_path

		row = {
			"scale_label": scale_label,
			"save_format": args.artif_save_format,
			"noise_model": args.noise_model,
			"background_estimator": background_stats["method"],
			"background_estimator_iterations": background_stats["iterations"],
			"nucleus_model": nucleus_metadata["model"],
			"nucleus_sigma_scale": nucleus_metadata["sigma_scale"],
			"nucleus_truncation_sigma": nucleus_metadata["truncation_sigma"],
			"nucleus_flux": nucleus_metadata["generated_flux"],
			"nucleus_peak": nucleus_metadata["generated_peak"],
			"noise_multiplier": float(noise_multiplier),
			"noise_scale_argument": float(args.noise_scale),
			"requested_noise_scale": float(noise_scale),
			"reference_background_level": background_stats["background_level"],
			"reference_noise_sample_mean": background_stats["noise_mean"],
			"reference_noise_sample_std": background_stats["noise_std"],
			"reference_robust_sigma": background_stats["robust_sigma_1p4826_mad"],
			"expected_noise_std": float(noise_scale * background_stats["noise_std"]),
			"background_level": background_stats["background_level"],
			"applied_background_mean": float(np.mean(noise_map)),
			"applied_background_median": float(np.median(noise_map)),
			"applied_background_std": float(np.std(noise_map)),
			"applied_noise_mean": float(np.mean(applied_noise)),
			"applied_noise_std": applied_noise_std,
			"applied_noise_min": float(np.min(applied_noise)),
			"applied_noise_max": float(np.max(applied_noise)),
			"output_file": artificial_image_path,
			"plot_file": artificial_plot_path,
		}
		row.update(summarize_array(i_fit_noisy, "image"))
		image_summary_rows.append(row)

	weights_plot = os.path.join(output_dir, "w_r.png")
	plot_w_r(radii, weights, weight_errors, output_dir, args.transition_radius_mm * 1e-3)
	output_files = {
		"weights_csv": weights_csv,
		"weights_plot": weights_plot,
		"hst_plot": os.path.join(output_dir, f"hst_image_{args.day_code}.png"),
		"artificial_nucleus_array": nucleus_array_path,
		"artificial_nucleus_plot": nucleus_plot_path,
		"noise_summary_csv": os.path.join(output_dir, "artificial_image_noise_summary.csv"),
		"fit_summary_txt": os.path.join(output_dir, "fit_summary.txt"),
		**artificial_output_paths,
	}
	summary_sections = build_summary_sections(
		args=args,
		paths=paths,
		run_label=run_label,
		output_dir=output_dir,
		observation_info=observation_info,
		hst_data=hst_data,
		radii=radii,
		particle_counts=particle_counts,
		roi_info=roi_info,
		scale=scale,
		scale_error=scale_error,
		background_stats=background_stats,
		nucleus_metadata=nucleus_metadata,
		output_files=output_files,
	)
	summary_csv, summary_txt = write_artificial_summary(output_dir, summary_sections, image_summary_rows)
	print(f"Artificial image noise summary CSV: {summary_csv}", flush=True)
	print(f"Fit summary TXT: {summary_txt}", flush=True)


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
	parser.add_argument("--noise-nucleus-ref",
	                    help="Shared noise/nucleus reference FITS (default: resolved HST input).",
	)
	parser.add_argument("--noise-scale", type=float, default=1.0)
	parser.add_argument("--noise-seed", type=int, default=0)
	parser.add_argument("--noise-clip-sigma", type=float, default=3.0)
	parser.add_argument("--noise-max-iterations", type=int, default=10)
	parser.add_argument("--noise-convergence-tol", type=float, default=0.0)
	parser.add_argument(
		"--nucleus-search-fraction",
		type=float,
		default=0.5,
		help="Central image fraction searched for the nucleus (default: 0.5).",
	)
	parser.add_argument(
		"--nucleus-sigma-scale",
		type=float,
		default=0.1,
		help="Gaussian sigma as a multiplier of detected core radius (default: 0.1).",
	)
	parser.add_argument(
		"--nucleus-truncation-sigma",
		type=float,
		default=10.0,
		help="Hard nucleus cutoff radius in Gaussian sigma units (default: 10.0).",
	)
	parser.add_argument(
		"--noise-model",
		choices=("gaus", "rawsample"),
		default="gaus",
		help="Generate Gaussian noise or resample centered HST noise values (default: gaus).",
	)
	parser.add_argument(
		"--artif-save-format",
		choices=("fits", "h5"),
		default="fits",
		help="Save synthesized images as FITS or HDF5 (default: fits).",
	)
	parser.add_argument("--remark", default="")
	return parser.parse_args()


if __name__ == "__main__":
	run_constrained_fit(parse_args())
