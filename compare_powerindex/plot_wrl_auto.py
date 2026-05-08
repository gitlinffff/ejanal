import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def fit_log_line(radius, weights):
	"""Fit log10(weights) = slope * log10(radius) + intercept."""
	log_r = np.log10(radius)
	log_w = np.log10(weights)
	A = np.vstack([log_r, np.ones(len(log_r))]).T
	slope, intercept = np.linalg.lstsq(A, log_w, rcond=None)[0]
	residuals = log_w - (slope * log_r + intercept)
	return slope, intercept, np.linalg.norm(residuals)


def evaluate_piecewise_fit(radius, weights, min_points=2):
	"""
	Choose between a single fit and a two-piece fit with one transition.

	The transition index is the last point in the left segment.
	"""
	n_points = len(radius)
	full_fit = fit_log_line(radius, weights)
	best = {
		"mode": "single",
		"error": full_fit[2],
		"segments": [(slice(None), full_fit)],
		"transition_idx": None,
	}

	if n_points < 2 * min_points:
		return best

	for split_idx in range(min_points - 1, n_points - min_points):
		left_fit = fit_log_line(radius[: split_idx + 1], weights[: split_idx + 1])
		right_fit = fit_log_line(radius[split_idx + 1 :], weights[split_idx + 1 :])
		total_error = np.hypot(left_fit[2], right_fit[2])
		if total_error < best["error"]:
			best = {
				"mode": "piecewise",
				"error": total_error,
				"segments": [
					(slice(0, split_idx + 1), left_fit),
					(slice(split_idx + 1, None), right_fit),
				],
				"transition_idx": split_idx,
			}

	return best


def add_radius_note(radius, transition_radius):
	lines = [
		f"begin = {radius[0]:.3e} m",
		f"transition = {transition_radius}",
		f"end = {radius[-1]:.3e} m",
	]
	plt.gca().text(
		0.03,
		0.03,
		"\n".join(lines),
		transform=plt.gca().transAxes,
		fontsize=10,
		bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
	)


def plot_w_r_auto(radius, weights, errors, wdir):
	"""Plot weights vs radius with automatic one-break piecewise fitting."""
	order = np.argsort(radius)
	radius = radius[order]
	weights = weights[order]
	errors = errors[order]

	fit_choice = evaluate_piecewise_fit(radius, weights)

	plt.figure(figsize=(8, 6))
	colors = ["#8c564b", "#ff7f0e"]
	for idx, (ss, (slope, intercept, _)) in enumerate(fit_choice["segments"]):
		xp = radius[ss]
		fit_line = 10 ** intercept * xp ** slope
		label = f"Power Law Fit {idx + 1} (slope={slope:.2f})"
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

	if fit_choice["transition_idx"] is not None:
		transition_radius = radius[fit_choice["transition_idx"]]
		plt.axvline(transition_radius, color="0.4", linestyle=":", linewidth=1)
		transition_text = f"{transition_radius:.3e} m"
	else:
		transition_text = "N/A (single fit)"

	add_radius_note(radius, transition_text)

	plt.ylim(weights.min() * 0.1, weights.max() * 10)
	plt.xlabel("Particle Radius (m)")
	plt.ylabel("Fitted Weights")
	plt.title("Weights vs. Radius")
	plt.legend(fontsize=11)
	plt.grid(True, which="both", ls="--", linewidth=0.5)
	plt.savefig(os.path.join(wdir, "w_r.png"), dpi=150, bbox_inches="tight", pad_inches=0.1)
	plt.close()


def plot_w(wdir):
	"""Plot from w_r.csv using automatic one-break piecewise fitting."""
	filepath = os.path.join(wdir, "w_r_piecewise_k1_-1.5_k2_-2.7_rb_3.0mm.csv")
	if not os.path.exists(filepath):
		print(f"Error: {filepath} not found.")
		return

	df = pd.read_csv(filepath)
	plot_w_r_auto(
		df["radius"].to_numpy(),
		df["weights"].to_numpy(),
		np.zeros_like(df["weights"].to_numpy()),
		wdir,
	)
	print("Plot saved as w_r.png")


if __name__ == "__main__":
	base_dir = "/Users/linfel/didymos/shortterm_anal/moreno_compare/day_11.86_fabio_BldRm_NuclOn_CstAlbd_Lst2Optm"
	sub_dirs = sorted(glob.glob(os.path.join(base_dir, "*")))
	for wdir in sub_dirs:
		plot_w(wdir)
