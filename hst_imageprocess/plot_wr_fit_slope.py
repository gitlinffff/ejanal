import glob
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import fit_image_regularize_summary as image_fit
from render_synthetic import plot_fitted_image


# -----------------------------
# User-adjustable fit settings
# -----------------------------
MIN_TOTAL_FIT_POINTS = 8
SMOOTH_TRANSITION_TAU = 0.01    # fixed logistic transition width in log10(radius)
CONTINUITY_PENALTY = 500.0        # soft penalty on the log10(weight) gap at transition
EDGE_TRANSITION_FRACTION = 0.05 # transition closer than this to an edge is single-like
SUMMARY_FILENAME = "w_r_fit_summary.csv"
PLOT_FILENAME = "w_r.png"
POWERLAW_WEIGHTS_FILENAME = "w_r_powerlaw.csv"
POWERLAW_IMAGE_FILENAME = "I_fit_powerlaw.h5"
POWERLAW_MODEL_FILENAME = "powerlaw_model.json"
PLOT_FIX_YLIM = (1e-2, 1e3)     # fixed y limits. Set to 'None' if using automatic y limits
TRUE_REFERENCE = "/Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed/day_64.44_370-500_step1/w_r.csv"
#TRUE_REFERENCE = None # set None to skip plotting the reference line.


@dataclass
class SmoothPiecewiseFit:
	slope1: float
	intercept1: float
	slope2: float
	intercept2: float
	transition_log_radius: float
	slope1_err: float
	slope2_err: float
	chi2: float
	chi2_data: float
	chi2_gap: float
	reduced_chi2: float
	continuity_gap_log_weight: float
	continuity_gap_residual: float
	n_points: int
	dof: int
	model: str
	success: bool
	message: str


def log_weight_error(weights, errors):
	"""Propagate weight uncertainty into log10(weight) uncertainty."""
	return errors / (weights * np.log(10.0))


def finite_positive_mask(radius, weights, errors):
	"""Keep only mathematically valid points for log-log fitting."""
	return (
		np.isfinite(radius)
		& np.isfinite(weights)
		& np.isfinite(errors)
		& (radius > 0.0)
		& (weights > 0.0)
		& (errors > 0.0)
	)


def transition_gate(log_radius, transition_log_radius, tau):
	"""Smooth transition from the first line to the second line."""
	arg = np.clip(-(log_radius - transition_log_radius) / tau, -700.0, 700.0)
	return 1.0 / (1.0 + np.exp(arg))


def smooth_piecewise_model(log_radius, params, tau=SMOOTH_TRANSITION_TAU):
	k1, b1, k2, b2, xt = params
	s = transition_gate(log_radius, xt, tau)
	return (1.0 - s) * (k1 * log_radius + b1) + s * (k2 * log_radius + b2)


def continuity_gap(params):
	"""Log10(weight) jump between the two fitted lines at the transition."""
	k1, b1, k2, b2, xt = params
	return (k1 * xt + b1) - (k2 * xt + b2)


def weighted_log_line_initial_guess(log_radius, log_weights, log_weight_err):
	A = np.column_stack([log_radius, np.ones_like(log_radius)])
	inv_var = 1.0 / log_weight_err**2
	cov = np.linalg.pinv(A.T @ (inv_var[:, None] * A))
	return cov @ (A.T @ (inv_var * log_weights))


def initial_piecewise_guess(log_radius, log_weights, log_weight_err):
	n = len(log_radius)
	mid = n // 2
	k_all, b_all = weighted_log_line_initial_guess(log_radius, log_weights, log_weight_err)
	if mid >= 2 and n - mid >= 2:
		k1, b1 = weighted_log_line_initial_guess(log_radius[:mid], log_weights[:mid], log_weight_err[:mid])
		k2, b2 = weighted_log_line_initial_guess(log_radius[mid:], log_weights[mid:], log_weight_err[mid:])
	else:
		k1, b1, k2, b2 = k_all, b_all, k_all, b_all
	return np.array([k1, b1, k2, b2, np.median(log_radius)], dtype=float)


def fit_smooth_piecewise(radius, weights, errors, tau=SMOOTH_TRANSITION_TAU):
	"""Weighted fit in log10(weights) and log10(radius) with a smooth two-line transition."""
	log_r = np.log10(radius)
	log_w = np.log10(weights)
	log_w_err = log_weight_error(weights, errors)
	valid = np.isfinite(log_r) & np.isfinite(log_w) & np.isfinite(log_w_err) & (log_w_err > 0.0)
	log_r = log_r[valid]
	log_w = log_w[valid]
	log_w_err = log_w_err[valid]

	n = len(log_r)
	if n < 5:
		return SmoothPiecewiseFit(
			np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, np.nan,
			np.inf, np.inf, np.inf, np.inf, np.nan, np.nan, n, 0,
			"failed", False, "too few points",
		)

	p0 = initial_piecewise_guess(log_r, log_w, log_w_err)
	x_min = float(np.min(log_r))
	x_max = float(np.max(log_r))
	x_span = max(x_max - x_min, tau)
	lower = [-np.inf, -np.inf, -np.inf, -np.inf, x_min - x_span]
	upper = [np.inf, np.inf, np.inf, np.inf, x_max + x_span]

	def data_residual(params):
		return (log_w - smooth_piecewise_model(log_r, params, tau)) / log_w_err

	def residual(params):
		gap_residual = np.sqrt(CONTINUITY_PENALTY) * continuity_gap(params)
		return np.r_[data_residual(params), gap_residual]

	result = least_squares(residual, p0, bounds=(lower, upper), max_nfev=20000)
	data_fun = data_residual(result.x)
	gap = float(continuity_gap(result.x))
	gap_residual = float(np.sqrt(CONTINUITY_PENALTY) * gap)
	chi2_data = float(np.sum(data_fun**2))
	chi2_gap = float(gap_residual**2)
	chi2 = chi2_data + chi2_gap
	dof = max(n - 5, 0)
	reduced_chi2 = chi2 / dof if dof > 0 else np.inf

	cov = np.full((5, 5), np.nan)
	if result.jac.shape[0] >= result.jac.shape[1]:
		jtj_inv = np.linalg.pinv(result.jac.T @ result.jac)
		scale = reduced_chi2 if np.isfinite(reduced_chi2) and reduced_chi2 > 1.0 else 1.0
		cov = jtj_inv * scale

	k1, b1, k2, b2, xt = result.x
	edge_margin = EDGE_TRANSITION_FRACTION * x_span
	model = "smooth_piecewise"
	if xt <= x_min + edge_margin or xt >= x_max - edge_margin:
		model = "single_like"

	return SmoothPiecewiseFit(
		slope1=float(k1),
		intercept1=float(b1),
		slope2=float(k2),
		intercept2=float(b2),
		transition_log_radius=float(xt),
		slope1_err=float(np.sqrt(max(cov[0, 0], 0.0))) if np.isfinite(cov[0, 0]) else np.nan,
		slope2_err=float(np.sqrt(max(cov[2, 2], 0.0))) if np.isfinite(cov[2, 2]) else np.nan,
		chi2=chi2,
		chi2_data=chi2_data,
		chi2_gap=chi2_gap,
		reduced_chi2=float(reduced_chi2),
		continuity_gap_log_weight=gap,
		continuity_gap_residual=gap_residual,
		n_points=n,
		dof=dof,
		model=model,
		success=bool(result.success),
		message=result.message,
	)


def add_radius_note(begin_radius, transition_text, end_radius):
	"""Print beginning, transition, and end radius on the plot in the requested order."""
	lines = [
		f"begin = {begin_radius:.3e} m",
		f"transition = {transition_text}",
		f"end = {end_radius:.3e} m",
	]
	plt.gca().text(
		0.03,
		0.03,
		"\n".join(lines),
		transform=plt.gca().transAxes,
		fontsize=10,
		bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
	)


def load_true_reference(path):
	"""Load reference radius/weight data for plotting, or return None when disabled."""
	if path is None:
		return None

	if not os.path.exists(path):
		print(f"Warning: TRUE_REFERENCE not found: {path}")
		return None

	df = pd.read_csv(path)
	required = {"radius", "weights"}
	missing = required - set(df.columns)
	if missing:
		print(f"Warning: TRUE_REFERENCE is missing columns: {sorted(missing)}")
		return None

	radius = df["radius"].to_numpy(dtype=float)
	weights = df["weights"].to_numpy(dtype=float)
	valid = np.isfinite(radius) & np.isfinite(weights) & (radius > 0.0) & (weights > 0.0)
	if not np.any(valid):
		print(f"Warning: TRUE_REFERENCE has no positive finite radius/weights: {path}")
		return None

	radius = radius[valid]
	weights = weights[valid]
	order = np.argsort(radius)
	return radius[order], weights[order]


def parse_subdir_metadata(wdir):
	sub_dir = os.path.basename(wdir)
	match = re.match(
		r"^day_(?P<day_number>\d+(?:\.\d+)?)_(?P<start>\d+)-(?P<stop>\d+)_step(?P<step>\d+)$",
		sub_dir,
	)
	lambda_match = re.match(r"^Lam2_(?P<value>.+)$", os.path.basename(os.path.dirname(wdir)))
	return {
		"sub_dir": sub_dir,
		"day_number": float(match.group("day_number")) if match else np.nan,
		"day_code": f"day_{match.group('day_number')}" if match else "unknown",
		"start": int(match.group("start")) if match else np.nan,
		"stop": int(match.group("stop")) if match else np.nan,
		"step_number": int(match.group("step")) if match else np.nan,
		"lambda_second": float(lambda_match.group("value")) if lambda_match else np.nan,
	}


def save_powerlaw_model(wdir, fit, fit_radius):
	"""Save exact smooth-power-law parameters for later cross-day application."""
	model = parse_subdir_metadata(wdir)
	model.update({
		"model": fit.model,
		"slope1": fit.slope1,
		"intercept1": fit.intercept1,
		"slope2": fit.slope2,
		"intercept2": fit.intercept2,
		"transition_log_radius": fit.transition_log_radius,
		"transition_radius_m": 10.0**fit.transition_log_radius,
		"transition_tau_log10_radius": SMOOTH_TRANSITION_TAU,
		"fit_radius_min_m": float(fit_radius[0]),
		"fit_radius_max_m": float(fit_radius[-1]),
		"n_fit_points": fit.n_points,
		"fit_success": fit.success,
	})
	path = Path(wdir) / POWERLAW_MODEL_FILENAME
	path.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
	return path


def build_summary_row(wdir, fit_radius, fit):
	row = parse_subdir_metadata(wdir)
	transition_radius = 10.0**fit.transition_log_radius if fit.model == "smooth_piecewise" else np.nan
	row.update(
		{
			"model": fit.model,
			"n_total": len(fit_radius),
			"n_valid": fit.n_points,
			"n_fit": fit.n_points,
			"tau_log10_radius": SMOOTH_TRANSITION_TAU,
			"continuity_penalty": CONTINUITY_PENALTY,
			"continuity_gap_log_weight": fit.continuity_gap_log_weight,
			"continuity_gap_residual": fit.continuity_gap_residual,
			"chi2": fit.chi2,
			"chi2_data": fit.chi2_data,
			"chi2_gap": fit.chi2_gap,
			"reduced_chi2": fit.reduced_chi2,
			"fit_success": fit.success,
			"fit_message": fit.message,
			"transition_radius": transition_radius,
			"transition_log_radius": fit.transition_log_radius,
			"fit1_start_radius": fit_radius[0],
			"fit1_end_radius": transition_radius if np.isfinite(transition_radius) else fit_radius[-1],
			"fit1_slope": fit.slope1,
			"fit1_intercept": fit.intercept1,
			"fit1_slope_error": fit.slope1_err,
			"fit2_start_radius": transition_radius,
			"fit2_end_radius": fit_radius[-1] if np.isfinite(transition_radius) else np.nan,
			"fit2_slope": fit.slope2,
			"fit2_intercept": fit.intercept2,
			"fit2_slope_error": fit.slope2_err,
		}
	)
	return row


def plot_w_r_auto(radius, weights, errors, wdir, return_fit=False):
	"""Plot weights vs radius and weighted smooth two-line power-law fit."""
	order = np.argsort(radius)
	radius = radius[order]
	weights = weights[order]
	errors = errors[order]

	valid = finite_positive_mask(radius, weights, errors)
	fit_radius = radius[valid]
	fit_weights = weights[valid]
	fit_errors = errors[valid]
	if len(fit_radius) < MIN_TOTAL_FIT_POINTS:
		print(f"Warning: only {len(fit_radius)} valid points in {wdir}; skipping fit.")
		return (None, None) if return_fit else None

	fit = fit_smooth_piecewise(fit_radius, fit_weights, fit_errors)
	if fit.success:
		save_powerlaw_model(wdir, fit, fit_radius)

	plt.figure(figsize=(8, 6))
	true_reference = load_true_reference(TRUE_REFERENCE)
	if true_reference is not None:
		ref_radius, ref_weights = true_reference
		plt.loglog(ref_radius, ref_weights, "b--", linewidth=1.5, alpha=0.65, zorder=9, label="True reference")

	plt.errorbar(
		fit_radius,
		fit_weights,
		yerr=fit_errors,
		fmt="o",
		ms=4,
		capsize=3,
		alpha=0.28,
		label="All valid weights",
	)
	plt.loglog(fit_radius, fit_weights, "o", ms=4, color="#289451", alpha=0.75, label="Used in fit")

	model_radius = np.logspace(np.log10(fit_radius[0]), np.log10(fit_radius[-1]), 400)
	model_log_radius = np.log10(model_radius)
	model_weights = 10.0**smooth_piecewise_model(
		model_log_radius,
		[fit.slope1, fit.intercept1, fit.slope2, fit.intercept2, fit.transition_log_radius],
		SMOOTH_TRANSITION_TAU,
	)
	label = (
		f"Smooth fit: slopes={fit.slope1:.2f}±{fit.slope1_err:.2f}, "
		f"{fit.slope2:.2f}±{fit.slope2_err:.2f}"
	)
	if fit.model == "single_like":
		label = f"Single-like smooth fit: slopes={fit.slope1:.2f}, {fit.slope2:.2f}"
	plt.loglog(model_radius, model_weights, "--", color="#FF8F00", linewidth=1.7, zorder=10, label=label)

	if fit.model == "smooth_piecewise":
		transition_radius = 10.0**fit.transition_log_radius
		plt.axvline(transition_radius, color="0.4", linestyle=":", linewidth=1)
		transition_text = f"{transition_radius:.3e} m"
	else:
		transition_text = "N/A (single-like fit)"

	add_radius_note(fit_radius[0], transition_text, fit_radius[-1])

	if PLOT_FIX_YLIM is not None:
		plt.ylim(*PLOT_FIX_YLIM)
	else:
		plt.ylim(fit_weights.min() * 0.1, fit_weights.max() * 10.0)

	plt.xlabel("Particle Radius (m)")
	plt.ylabel("Fitted Weights")
	plt.title("Weights vs. Radius")
	plt.legend(fontsize=9)
	plt.grid(True, which="both", ls="--", linewidth=0.5)
	plt.savefig(os.path.join(wdir, PLOT_FILENAME), dpi=150, bbox_inches="tight", pad_inches=0.1)
	plt.close()

	row = build_summary_row(wdir, fit_radius, fit)
	return (row, fit) if return_fit else row


def plot_w(wdir, return_fit=False):
	"""Read w_r.csv from one subdirectory, create plot, and return one summary row."""
	filepath = os.path.join(wdir, "w_r.csv")
	if not os.path.exists(filepath):
		print(f"Error: {filepath} not found.")
		return (None, None) if return_fit else None

	df = pd.read_csv(filepath)
	required = {"radius", "weights", "errors"}
	missing = required - set(df.columns)
	if missing:
		print(f"Error: {filepath} is missing columns: {sorted(missing)}")
		return (None, None) if return_fit else None

	result = plot_w_r_auto(
		df["radius"].to_numpy(dtype=float),
		df["weights"].to_numpy(dtype=float),
		df["errors"].to_numpy(dtype=float),
		wdir,
		return_fit,
	)
	row = result[0] if return_fit else result
	if row is not None:
		print(f"Plot saved as {os.path.join(wdir, PLOT_FILENAME)}")
	return result


def smooth_powerlaw_weights(radius, fit, tau=SMOOTH_TRANSITION_TAU):
	"""Evaluate the exact fitted smooth power law at every positive radius."""
	radius = np.asarray(radius, dtype=float)
	if np.any(~np.isfinite(radius)) or np.any(radius <= 0.0):
		raise ValueError("All basis radii must be positive and finite")
	params = [
		fit.slope1,
		fit.intercept1,
		fit.slope2,
		fit.intercept2,
		fit.transition_log_radius,
	]
	weights = 10.0**smooth_piecewise_model(np.log10(radius), params, tau)
	if np.any(~np.isfinite(weights)) or np.any(weights <= 0.0):
		raise ValueError("The fitted smooth power law produced invalid weights")
	return weights


def update_powerlaw_summary(wdir, values):
	"""Replace the power-law section in fit_summary.txt without duplicate rerun entries."""
	path = Path(wdir) / "fit_summary.txt"
	marker = "\nPower-law Reconstruction\n"
	text = path.read_text(encoding="utf-8") if path.exists() else "Fit Summary\n===========\n"
	text = text.split(marker, 1)[0].rstrip()
	lines = ["", "", "Power-law Reconstruction", "------------------------"]
	lines.extend(f"{key}: {value}" for key, value in values.items())
	path.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")


def fit_and_synthesize_powerlaw(wdir, sim_stack, radius, pixel_km):
	"""Fit smooth power-law weights and synthesize their basis-weighted image."""
	wdir = Path(wdir)
	try:
		row, fit = plot_w(str(wdir), return_fit=True)
		if row is None or fit is None or not fit.success:
			raise ValueError("No successful smooth power-law fit was available")

		weight_table = pd.read_csv(wdir / "w_r.csv")
		table_radius = weight_table["radius"].to_numpy(dtype=float)
		radius = np.asarray(radius, dtype=float)
		if sim_stack.shape[-1] != len(radius) or not np.allclose(table_radius, radius):
			raise ValueError("Basis stack radii do not match w_r.csv")

		powerlaw_weights = smooth_powerlaw_weights(radius, fit)
		powerlaw_table = weight_table.copy()
		powerlaw_table.insert(2, "original_weights", powerlaw_table["weights"])
		powerlaw_table["weights"] = powerlaw_weights
		weights_path = wdir / POWERLAW_WEIGHTS_FILENAME
		powerlaw_table.to_csv(weights_path, index=False)

		I_fit_powerlaw = (sim_stack.reshape(-1, sim_stack.shape[-1]) @ powerlaw_weights).reshape(
			sim_stack.shape[:2]
		)
		image_path = wdir / POWERLAW_IMAGE_FILENAME
		image_fit.save_array_to_h5(str(image_path), "intensity", I_fit_powerlaw)

		plot_paths = {}
		for vmin in (-8, -7, -6):
			path = wdir / f"fitted_powerlaw_image_vmin{vmin}.png"
			plot_fitted_image(I_fit_powerlaw, pixel_km, vmin, str(path))
			plot_paths[f"fitted_powerlaw_image_vmin{vmin}"] = path

		original_mass = image_fit.constrain_mass(str(wdir), "w_r.csv", write=False)
		powerlaw_mass = image_fit.constrain_mass(str(wdir), POWERLAW_WEIGHTS_FILENAME, write=False)
		image_fit.write_mass_summary(str(wdir), original_mass, powerlaw_mass)

		transition_radius = 10.0**fit.transition_log_radius
		summary = {
			"status": "success",
			"fit1_slope": f"{fit.slope1:.16e}",
			"fit1_intercept": f"{fit.intercept1:.16e}",
			"fit2_slope": f"{fit.slope2:.16e}",
			"fit2_intercept": f"{fit.intercept2:.16e}",
			"transition_radius_m": f"{transition_radius:.16e}",
			"transition_log10_radius": f"{fit.transition_log_radius:.16e}",
			"transition_tau_log10_radius": f"{SMOOTH_TRANSITION_TAU:.16e}",
			"weight_model": "exact smooth_piecewise_model; no renormalization",
			"original_fit_mass_kg": f"{original_mass:.8e}",
			"smooth_powerlaw_mass_kg": f"{powerlaw_mass:.8e}",
			"powerlaw_model_json": wdir / POWERLAW_MODEL_FILENAME,
			"w_r_powerlaw_csv": weights_path,
			"I_fit_powerlaw_h5": image_path,
		}
		summary.update(plot_paths)
		update_powerlaw_summary(wdir, summary)
		row.update({
			"original_fit_mass_kg": original_mass,
			"smooth_powerlaw_mass_kg": powerlaw_mass,
			"powerlaw_status": "success",
		})
		print(f"Power-law fitted image saved as {image_path}")
		return row
	except Exception as exc:
		message = str(exc)
		print(f"Warning: power-law reconstruction skipped for {wdir}: {message}")
		update_powerlaw_summary(wdir, {"status": "failed", "message": message})
		return None


def save_summary_rows(base_dir, rows):
	"""Save collected smooth-power-law fit results for one parent directory."""
	if not rows:
		print("No valid w_r.csv files were processed.")
		return None

	summary_path = os.path.join(base_dir, SUMMARY_FILENAME)
	pd.DataFrame(rows).to_csv(summary_path, index=False)
	print(f"Summary saved as {summary_path}")
	return summary_path


def process_base_dir(base_dir):
	"""Process all immediate subdirectories containing w_r.csv."""
	sub_dirs = sorted(path for path in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(path))
	rows = []
	for wdir in sub_dirs:
		row = plot_w(wdir)
		if row is not None:
			rows.append(row)
	return save_summary_rows(base_dir, rows)


def plot_smooth_transition_test():
	"""
	Plot transition_gate for several values of tau.

	Smaller tau gives a sharper transition near transition_log_radius.
	Larger tau gives a broader, smoother transition.
	"""
	log_radius = np.linspace(-2.3, -1.0, 1000)
	transition_log_radius = -1.52

	# Adjust these values to examine transition sharpness.
	tau_values = [0.01, 0.03, 0.07, 0.15, 0.30]

	fig, ax = plt.subplots(figsize=(8, 5))

	for tau in tau_values:
		gate = transition_gate(
			log_radius=log_radius,
			transition_log_radius=transition_log_radius,
			tau=tau,
		)
		ax.plot(log_radius, gate, linewidth=2, label=fr"$\tau={tau}$")

	ax.axvline(
		transition_log_radius,
		linestyle="--",
		linewidth=1.5,
		label=fr"Transition: $\log_{{10}}(r)={transition_log_radius}$",
	)
	ax.axhline(0.5, linestyle=":", linewidth=1)

	ax.set_xlabel(r"$\log_{10}(\mathrm{radius})$")
	ax.set_ylabel("Transition gate")
	ax.set_title("Sensitivity of Smooth Transition Gate to $\\tau$")
	ax.set_xlim(-2.3, -1.0)
	ax.set_ylim(-0.03, 1.03)
	ax.grid(True, alpha=0.3)
	ax.legend()
	fig.tight_layout()
	plt.show()

	return fig, ax


if __name__ == "__main__":
	#BASE_DIR = "/Users/linfel/didymos/longterm_anal/day_64.44_AutoMask_NuclRm_LogFit_Reg_Lam1_2.0"
	#process_base_dir(BASE_DIR)
	ROOT_DIR = Path(
		"/Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed/fits_scale1_logr_lambda1_sweep"
	)

	BASE_DIRS = sorted(
		[path for path in ROOT_DIR.glob("fits_regtest_scale1_lam1_*") if path.is_dir()],
		key=lambda path: float(path.name.split("lam1_")[-1]),
	)

	for BASE_DIR in BASE_DIRS:
		process_base_dir(str(BASE_DIR))	
