import argparse
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib
import numpy as np
import pandas as pd
from astropy.io import fits

SCRIPT_DIR = Path(__file__).resolve().parent
EJANAL_DIR = SCRIPT_DIR.parent
if str(EJANAL_DIR) not in sys.path:
	sys.path.insert(0, str(EJANAL_DIR))

from coordinates import day_hstfile_mapping

DEFAULT_DAY_CODE = "day_64.44"
DEFAULT_OUTPUT_DIR = "/Users/linfel/didymos/test_tail_extraction"
HST_ROOT = "/Users/linfel/didymos/hst_raw_JianyangLi/"


def load_hst_data(hst_path):
	with fits.open(hst_path) as hdul:
		data = np.asarray(hdul[0].data, dtype=float)
		header = hdul[0].header.copy()
	return data, header


def check_hst_data(data, header):
	blank_value = header.get("BLANK")
	checks = {
		"shape": data.shape,
		"total_pixels": int(data.size),
		"finite_pixels": int(np.isfinite(data).sum()),
		"nan_pixels": int(np.isnan(data).sum()),
		"posinf_pixels": int(np.isposinf(data).sum()),
		"neginf_pixels": int(np.isneginf(data).sum()),
		"negative_pixels": int((np.isfinite(data) & (data < 0)).sum()),
		"zero_pixels": int((np.isfinite(data) & (data == 0)).sum()),
		"blank_header_value": blank_value,
		"blank_value_pixels": int((data == blank_value).sum()) if blank_value is not None else 0,
	}
	return checks


def method1_learn_background_noise(hst_path, data, clip_sigma, max_iterations=5, convergence_tol=0.0):
	"""
	Method 1: iteratively estimate background level and background pixels using
	median/MAD clipping on the whole finite image.
	"""
	finite = np.isfinite(data)
	if not finite.any():
		raise ValueError(f"No finite pixels found in reference HST image: {hst_path}")
	if max_iterations < 1:
		raise ValueError("max_iterations must be at least 1")

	background_mask = finite.copy()
	previous_level = None
	iteration_history = []
	for iteration in range(1, max_iterations + 1):
		background_pixels = data[background_mask]
		background_level = float(np.median(background_pixels))
		mad = float(np.median(np.abs(background_pixels - background_level)))
		robust_sigma = float(1.4826 * mad)
		if robust_sigma == 0.0:
			next_background_mask = finite.copy()
		else:
			next_background_mask = finite & (np.abs(data - background_level) <= clip_sigma * robust_sigma)

		level_delta = np.nan if previous_level is None else abs(background_level - previous_level)
		iteration_history.append({
			"iteration": iteration,
			"input_background_pixels": int(background_mask.sum()),
			"output_background_pixels": int(next_background_mask.sum()),
			"background_level": background_level,
			"mad": mad,
			"robust_sigma": robust_sigma,
			"background_level_delta": float(level_delta),
		})

		background_mask = next_background_mask
		if previous_level is not None and level_delta <= convergence_tol:
			break
		previous_level = background_level

	final_background_pixels = data[background_mask]
	if final_background_pixels.size == 0:
		raise ValueError(f"Unable to determine final background mask for {hst_path}")
	background_level = float(np.median(final_background_pixels))
	mad = float(np.median(np.abs(final_background_pixels - background_level)))
	robust_sigma = float(1.4826 * mad)
	noise_samples = data[background_mask] - background_level
	noise_samples = noise_samples[np.isfinite(noise_samples)]
	if noise_samples.size == 0:
		raise ValueError(f"Unable to extract background-noise samples from {hst_path}")

	signal_threshold = background_level + clip_sigma * robust_sigma
	signal_mask = finite & (data > signal_threshold)

	return {
		"method": "method1_iterative_robust_median_mad",
		"iterations": len(iteration_history),
		"background_region_pixels": int(background_mask.sum()),
		"background_level": background_level,
		"mad": mad,
		"robust_sigma_1p4826_mad": robust_sigma,
		"signal_threshold": float(signal_threshold),
		"signal_pixels": int(signal_mask.sum()),
		"noise_mean": float(np.mean(noise_samples)),
		"noise_std": float(np.std(noise_samples)),
		"mask": background_mask,
		"signal_mask": signal_mask,
		"noise_samples": noise_samples,
		"iteration_history": iteration_history,
	}


def method2_direct_mean_std(data):
	"""Method 2: direct mean, median, and standard deviation in the whole finite image."""
	background_pixels = data[np.isfinite(data)]
	if background_pixels.size == 0:
		raise ValueError("No finite pixels found in HST image.")

	background_mean = float(np.mean(background_pixels))
	background_median = float(np.median(background_pixels))
	background_level = background_median
	noise_samples = background_pixels - background_level
	return {
		"method": "method2_direct_whole_finite_stats",
		"background_region_pixels": int(background_pixels.size),
		"background_level": background_level,
		"background_mean": background_mean,
		"background_median": background_median,
		"noise_mean": float(np.mean(noise_samples)),
		"noise_std": float(np.std(noise_samples)),
		"sample_min": float(np.min(background_pixels)),
		"sample_max": float(np.max(background_pixels)),
		"noise_samples": noise_samples,
	}


def all_finite_stats(data):
	finite = data[np.isfinite(data)]
	return {
		"method": "all_finite_pixels_direct",
		"background_region_pixels": int(finite.size),
		"background_level": float(np.mean(finite)),
		"median": float(np.median(finite)),
		"noise_std": float(np.std(finite)),
		"sample_min": float(np.min(finite)),
		"sample_max": float(np.max(finite)),
	}


def plot_histogram(methods, output_path, title="Background Noise Distribution"):
	import matplotlib.pyplot as plt

	styles = [
		{"color": "tab:blue", "alpha": 0.60, "sigma_linestyle": "--"},
		{"color": "tab:orange", "alpha": 0.35, "sigma_linestyle": ":"},
		{"color": "tab:green", "alpha": 0.35, "sigma_linestyle": "-."},
	]
	fig, ax = plt.subplots(figsize=(9, 6))
	ax.axvline(0.0, color="black", linewidth=1.2, label="zero after background subtraction")
	for index, method in enumerate(methods):
		style = styles[index % len(styles)]
		label = method.get("label", method["method"])
		ax.hist(
			method["noise_samples"],
			bins=180,
			alpha=style["alpha"],
			density=True,
			color=style["color"],
			label=f"{label} noise samples",
		)
		sigma = method.get("robust_sigma_1p4826_mad", method.get("noise_std"))
		if sigma is not None:
			ax.axvline(
				sigma,
				color=style["color"],
				linestyle=style["sigma_linestyle"],
				linewidth=1.4,
				label=f"{label} sigma",
			)
			ax.axvline(-sigma, color=style["color"], linestyle=style["sigma_linestyle"], linewidth=1.4)

	ax.set_yscale("log")
	ax.set_xlabel("Background-subtracted pixel value")
	ax.set_ylabel("Probability density")
	ax.set_title(title)
	ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
	ax.legend(fontsize=9)
	fig.tight_layout()
	fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)
	return output_path


def plot_image_diagnostics(data, day_code, method1_mask, signal_mask, output_dir):
	import matplotlib.pyplot as plt

	finite = np.isfinite(data)
	positive = finite & (data > 0.0)
	log_data = np.full(data.shape, np.nan, dtype=float)
	log_data[positive] = np.log10(data[positive])

	plots = [
		(
			"original_hst_log10_finite_positive.png",
			log_data,
			f"{day_code} Original HST data, log10(finite positive pixels)",
			"cividis",
			None,
			None,
		),
		(
			"method1_clipped_background_mask.png",
			method1_mask.astype(float),
			f"{day_code} Method 1 final background pixels",
			"gray",
			0.0,
			1.0,
		),
		(
			"method1_signal_mask.png",
			signal_mask.astype(float),
			f"{day_code} Method 1 signal pixels",
			"gray",
			0.0,
			1.0,
		),
		(
			"nan_pixels.png",
			np.isnan(data).astype(float),
			f"{day_code} NaN pixels",
			"gray",
			0.0,
			1.0,
		),
		(
			"negative_pixels.png",
			(finite & (data < 0.0)).astype(float),
			f"{day_code} Negative finite pixels",
			"gray",
			0.0,
			1.0,
		),
	]

	output_paths = {}
	for filename, image, title, cmap, vmin, vmax in plots:
		path = output_dir / filename
		fig, ax = plt.subplots(figsize=(8, 8))
		im = ax.imshow(image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
		ax.set_title(title)
		ax.set_xlabel("x pixel")
		ax.set_ylabel("y pixel")
		fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
		fig.tight_layout()
		fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.1)
		plt.close(fig)
		output_paths[filename] = path
	return output_paths


def write_report(output_dir, hst_path, checks, method1, method2, finite_stats, histogram_paths):
	rows = [
		{k: v for k, v in method1.items() if k not in {"mask", "signal_mask", "noise_samples", "iteration_history"}},
		{k: v for k, v in method2.items() if k != "noise_samples"},
		finite_stats,
	]
	summary_csv = output_dir / "background_noise_method_comparison.csv"
	pd.DataFrame(rows).to_csv(summary_csv, index=False)

	report_path = output_dir / "background_noise_method_comparison.txt"
	with open(report_path, "w", encoding="utf-8") as handle:
		handle.write(f"HST path: {hst_path}\n\n")
		handle.write("Data checks\n")
		for key, value in checks.items():
			handle.write(f"  {key}: {value}\n")
		handle.write("\nMethod 1 iteration history\n")
		handle.write(
			"  iteration  input_pixels  output_pixels  background_level  "
			"mad  robust_sigma  level_delta\n"
		)
		for row in method1["iteration_history"]:
			handle.write(
				f"  {row['iteration']:9d}  "
				f"{row['input_background_pixels']:12d}  "
				f"{row['output_background_pixels']:13d}  "
				f"{row['background_level']:.8e}  "
				f"{row['mad']:.8e}  "
				f"{row['robust_sigma']:.8e}  "
				f"{row['background_level_delta']:.8e}\n"
			)
		handle.write("\nInterpretation\n")
		handle.write(
			"Method 1 starts from all finite pixels, uses the median as the background level, "
			"then MAD = median(|x - median|), and iteratively recomputes these values after "
			"masking pixels outside clip_sigma*robust_sigma. "
			"For Gaussian noise, 1.4826*MAD estimates the standard deviation while being less sensitive "
			"to stars, comet signal, cosmic rays, and other outliers.\n"
		)
		handle.write(
			"Method 2 computes direct mean, median, and standard deviation over all finite pixels. "
			"Its background_level is the median, while background_mean is included to show sensitivity "
			"to outlier tails and non-background contamination.\n\n"
		)
		handle.write(f"Summary CSV: {summary_csv}\n")
		handle.write(f"Comparison histogram: {histogram_paths['comparison']}\n")
		handle.write(f"Method 1 histogram: {histogram_paths['method1']}\n")
	return summary_csv, report_path


def main():
	parser = argparse.ArgumentParser(description="Compare robust and direct HST background/noise estimates.")
	parser.add_argument("--day-code", default=DEFAULT_DAY_CODE)
	parser.add_argument("--stack-num", type=int, default=4)
	parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Parent directory for per-stack outputs.")
	parser.add_argument("--clip-sigma", type=float, default=3.0)
	parser.add_argument("--max-iterations", type=int, default=10)
	parser.add_argument("--convergence-tol", type=float, default=0.0)
	args = parser.parse_args()
	matplotlib.use("Agg")

	output_parent_dir = Path(args.output_dir).expanduser().resolve()

	stack_num = range(1, 17)
	for num in stack_num:
		hst_path = os.path.join(HST_ROOT, f"17293/stack_{num:02d}.fits")
		if not os.path.exists(hst_path):
			continue
		output_dir = output_parent_dir / f"day_13129_stack_{num:02d}"
		output_dir.mkdir(parents=True, exist_ok=True)

		data, header = load_hst_data(hst_path)
		checks = check_hst_data(data, header)
		finite_data = data[np.isfinite(data)]
		if finite_data.size == 0:
			raise ValueError(f"No finite pixels found in {hst_path}")

		method1 = method1_learn_background_noise(
			hst_path,
			data,
			args.clip_sigma,
			args.max_iterations,
			args.convergence_tol,
		)
		method2 = method2_direct_mean_std(data)
		finite_stats = all_finite_stats(data)

		method1_plot = {**method1, "label": "Method 1"}
		method2_plot = {**method2, "label": "Method 2"}
		comparison_histogram_path = plot_histogram(
			[method1_plot, method2_plot],
			output_dir / "background_noise_histogram.png",
		)
		method1_histogram_path = plot_histogram(
			[method1_plot],
			output_dir / "method1_background_noise_histogram.png",
			"Method 1 Background Noise Distribution",
		)
		histogram_paths = {
			"comparison": comparison_histogram_path,
			"method1": method1_histogram_path,
		}
		diagnostic_paths = plot_image_diagnostics(data, args.day_code, method1["mask"], method1["signal_mask"], output_dir)
		summary_csv, report_path = write_report(
			output_dir,
			hst_path,
			checks,
			method1,
			method2,
			finite_stats,
			histogram_paths,
		)

		print(f"Summary CSV: {summary_csv}")
		print(f"Report: {report_path}")
		print(f"Comparison histogram: {comparison_histogram_path}")
		print(f"Method 1 histogram: {method1_histogram_path}")
		for name, path in diagnostic_paths.items():
			print(f"{name}: {path}")


if __name__ == "__main__":
	main()
