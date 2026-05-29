import glob
import os
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def fit_log_line(radius, weights, errors):
	"""Fit log10(weights) = slope * log10(radius) + intercept."""
	log_r = np.log10(radius)
	log_w = np.log10(weights)
	log_w_err = errors / (weights * np.log(10.0))
	valid = np.isfinite(log_r) & np.isfinite(log_w) & np.isfinite(log_w_err) & (log_w_err > 0)
	log_r = log_r[valid]
	log_w = log_w[valid]
	log_w_err = log_w_err[valid]
	A = np.vstack([log_r, np.ones(len(log_r))]).T
	W = np.diag(1.0 / log_w_err**2)
	cov = np.linalg.inv(A.T @ W @ A)
	slope, intercept = cov @ (A.T @ W @ log_w)
	residuals = log_w - (slope * log_r + intercept)
	slope_err = np.sqrt(cov[0, 0])
	return slope, intercept, slope_err, np.linalg.norm(residuals)


def evaluate_piecewise_fit(radius, weights, errors, min_points=4):
	"""
	Choose between a single fit and a two-piece fit with one transition.

	The transition index is the last point in the left segment.
	"""
	full_fit = fit_log_line(radius, weights, errors)
	best = {
		"error": full_fit[3],
		"segments": [(slice(None), full_fit)],
		"transition_idx": None,
	}

	n_points = len(radius)
	if n_points < 2 * min_points:
		return best

	for split_idx in range(min_points - 1, n_points - min_points):
		left_fit = fit_log_line(radius[: split_idx + 1], weights[: split_idx + 1], errors[: split_idx + 1])
		right_fit = fit_log_line(radius[split_idx + 1 :], weights[split_idx + 1 :], errors[split_idx + 1 :])
		total_error = np.hypot(left_fit[3], right_fit[3])
		if total_error < best["error"]:
			best = {
				"error": total_error,
				"segments": [
					(slice(0, split_idx + 1), left_fit),
					(slice(split_idx + 1, None), right_fit),
				],
				"transition_idx": split_idx,
			}

	return best


def select_fit_core(radius, weights, errors, min_points=8, max_trim_fraction=0.18, trim_penalty=0.005):
	"""
	Trim hooked end points and keep one contiguous core for fitting.
	"""
	n_points = len(radius)
	if n_points <= min_points:
		return slice(None), evaluate_piecewise_fit(radius, weights, errors)

	max_trim = min(max(3, int(np.ceil(n_points * max_trim_fraction))), n_points - min_points)
	best_slice = slice(None)
	best_fit = evaluate_piecewise_fit(radius, weights, errors)
	best_score = best_fit["error"] / np.sqrt(n_points)

	for left_trim in range(max_trim + 1):
		for right_trim in range(max_trim + 1):
			start = left_trim
			stop = n_points - right_trim
			if stop - start < min_points:
				continue

			core_radius = radius[start:stop]
			core_weights = weights[start:stop]
			core_errors = errors[start:stop]
			fit_choice = evaluate_piecewise_fit(core_radius, core_weights, core_errors)
			score = fit_choice["error"] / np.sqrt(len(core_radius)) + trim_penalty * (left_trim + right_trim)
			if score < best_score:
				best_score = score
				best_slice = slice(start, stop)
				best_fit = fit_choice

	return best_slice, best_fit


def reject_internal_outliers(radius, weights, min_points=8, threshold_floor=0.18, sigma=5.0):
	"""Drop isolated interior points that deviate strongly from local log-log interpolation."""
	mask = np.ones(len(radius), dtype=bool)
	if len(radius) < min_points + 2:
		return mask

	while mask.sum() >= min_points + 1:
		keep_idx = np.flatnonzero(mask)
		log_r = np.log10(radius[keep_idx])
		log_w = np.log10(weights[keep_idx])
		deviation = np.full(len(keep_idx), np.nan)

		for idx in range(1, len(keep_idx) - 1):
			left_r = log_r[idx - 1]
			right_r = log_r[idx + 1]
			if right_r == left_r:
				ref = 0.5 * (log_w[idx - 1] + log_w[idx + 1])
			else:
				frac = (log_r[idx] - left_r) / (right_r - left_r)
				ref = log_w[idx - 1] + frac * (log_w[idx + 1] - log_w[idx - 1])
			deviation[idx] = abs(log_w[idx] - ref)

		core_deviation = deviation[1:-1]
		median = np.nanmedian(core_deviation)
		mad = np.nanmedian(np.abs(core_deviation - median))
		scale = 1.4826 * mad
		threshold = max(threshold_floor, sigma * scale)
		bad = np.flatnonzero(deviation > threshold)
		if len(bad) == 0:
			break

		worst = bad[np.nanargmax(deviation[bad])]
		mask[keep_idx[worst]] = False

	if mask.sum() < min_points:
		return np.ones(len(radius), dtype=bool)
	return mask


def add_radius_note(begin_radius, transition_text, end_radius):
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


def build_summary_row(wdir, fit_radius, fit_choice):
	sub_dir = os.path.basename(wdir)
	match = re.match(
		r"^day_(?P<day_number>\d+(?:\.\d+)?)_.+_step(?P<step_number>\d+)$",
		sub_dir,
	)
	day_number = float(match.group("day_number")) if match else np.nan
	step_number = int(match.group("step_number")) if match else np.nan

	row = {
		"sub_dir": sub_dir,
		"day_number": day_number,
		"step_number": step_number,
		"fit1_start_radius": fit_radius[0],
		"fit1_end_radius": fit_radius[-1],
		"fit1_slope": fit_choice["segments"][0][1][0],
		"fit1_slope_error": fit_choice["segments"][0][1][2],
		"fit2_start_radius": np.nan,
		"fit2_end_radius": np.nan,
		"fit2_slope": np.nan,
		"fit2_slope_error": np.nan,
	}

	if fit_choice["transition_idx"] is not None:
		left_slice, left_fit = fit_choice["segments"][0]
		right_slice, right_fit = fit_choice["segments"][1]
		row.update(
			{
				"fit1_start_radius": fit_radius[left_slice][0],
				"fit1_end_radius": fit_radius[left_slice][-1],
				"fit1_slope": left_fit[0],
				"fit1_slope_error": left_fit[2],
				"fit2_start_radius": fit_radius[right_slice][0],
				"fit2_end_radius": fit_radius[right_slice][-1],
				"fit2_slope": right_fit[0],
				"fit2_slope_error": right_fit[2],
			}
		)

	return row


def plot_w_r_auto(radius, weights, errors, wdir):
	"""Plot weights vs radius with automatic one-break piecewise fitting."""
	order = np.argsort(radius)
	radius = radius[order]
	weights = weights[order]
	errors = errors[order]

	core_slice, _ = select_fit_core(radius, weights, errors)
	fit_mask = np.zeros(len(radius), dtype=bool)
	fit_mask[core_slice] = True
	core_radius = radius[core_slice]
	core_weights = weights[core_slice]
	core_mask = reject_internal_outliers(core_radius, core_weights)
	fit_mask[np.flatnonzero(fit_mask)] = core_mask
	fit_radius = radius[fit_mask]
	fit_weights = weights[fit_mask]
	fit_errors = errors[fit_mask]
	fit_choice = evaluate_piecewise_fit(fit_radius, fit_weights, fit_errors)

	plt.figure(figsize=(8, 6))
	colors = ["#8c564b", "#ff7f0e"]
	for idx, (ss, (slope, intercept, slope_err, _)) in enumerate(fit_choice["segments"]):
		xp = fit_radius[ss]
		fit_line = 10 ** intercept * xp ** slope
		label = f"Power Law Fit {idx + 1} (slope={slope:.2f}±{slope_err:.2f})"
		plt.loglog(xp, fit_line, "--", color=colors[idx % len(colors)], zorder=10, label=label)

	plt.errorbar(
		radius,
		weights,
		yerr=errors,
		fmt="bo",
		ms=4,
		capsize=3,
		alpha=0.4,
		label="Fitted Weights",
	)

	if np.any(~fit_mask):
		plt.loglog(radius[~fit_mask], weights[~fit_mask], "rx", ms=6, mew=1.5, label="Ignored Outlier")

	if fit_choice["transition_idx"] is not None:
		transition_radius = fit_radius[fit_choice["transition_idx"]]
		plt.axvline(transition_radius, color="0.4", linestyle=":", linewidth=1)
		transition_text = f"{transition_radius:.3e} m"
	else:
		transition_text = "N/A (single fit)"

	add_radius_note(fit_radius[0], transition_text, fit_radius[-1])

	plt.ylim(weights.min() * 0.1, weights.max() * 10)
	plt.xlabel("Particle Radius (m)")
	plt.ylabel("Fitted Weights")
	plt.title("Weights vs. Radius")
	plt.legend(fontsize=11)
	plt.grid(True, which="both", ls="--", linewidth=0.5)
	plt.savefig(os.path.join(wdir, "w_r.png"), dpi=150, bbox_inches="tight", pad_inches=0.1)
	plt.close()

	return build_summary_row(wdir, fit_radius, fit_choice)


def plot_w(wdir):
	"""Plot from w_r.csv using automatic one-break piecewise fitting."""
	filepath = os.path.join(wdir, "w_r.csv")
	if not os.path.exists(filepath):
		print(f"Error: {filepath} not found.")
		return None

	df = pd.read_csv(filepath)
	row = plot_w_r_auto(
		df["radius"].to_numpy(),
		df["weights"].to_numpy(),
		df["errors"].to_numpy(),
		wdir,
	)
	print(f"Plot saved as {os.path.join(wdir, 'w_r.png')}")
	return row


def process_base_dir(base_dir):
	sub_dirs = sorted(path for path in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(path))
	rows = []
	for wdir in sub_dirs:
		row = plot_w(wdir)
		if row is not None:
			rows.append(row)

	if not rows:
		return None

	summary_path = os.path.join(base_dir, "w_r_fit_summary_1.csv")
	pd.DataFrame(rows).to_csv(summary_path, index=False)
	print(f"Summary saved as {summary_path}")
	return summary_path


if __name__ == "__main__":
	base_dir="/Users/linfel/didymos/longterm_anal/day_64.44_fabio_BldRm_NuclRm_CstAlbd_Lst2Optm"
	process_base_dir(base_dir)
