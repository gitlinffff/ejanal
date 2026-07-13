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
from matplotlib.path import Path as MplPath

SCRIPT_DIR = Path(__file__).resolve().parent
EJANAL_DIR = SCRIPT_DIR.parent
if str(EJANAL_DIR) not in sys.path:
	sys.path.insert(0, str(EJANAL_DIR))

from coordinates import day_hstfile_mapping

DEFAULT_DAY_CODE = "day_64.44"
DEFAULT_OUTPUT_DIR ="/Users/linfel/didymos/test_tail_extraction/background_noise_compare_1"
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


def draw_polygon_region(data, timeout=180):
	"""Prompt for a polygon and return a finite-pixel mask inside it."""
	import matplotlib.pyplot as plt

	finite = np.isfinite(data)
	display = np.full(data.shape, np.nan, dtype=float)
	positive = finite & (data > 0.0)
	display[positive] = np.log10(data[positive])
	if not np.isfinite(display).any():
		display[finite] = data[finite]

	cmap = plt.get_cmap("cividis").copy()
	cmap.set_bad(color="black")  # plot np.nan as black

	fig, ax = plt.subplots(figsize=(10, 10))
	ax.imshow(display, origin="lower", cmap=cmap, vmin=-8)
	ax.set_title("Click star-free background polygon vertices, then press Enter.")
	ax.set_xlabel("x pixel")
	ax.set_ylabel("y pixel")
	plt.show(block=False)

	print("Draw the star-free background polygon. Press Enter or middle-click when finished.")
	try:
		vertices = plt.ginput(n=-1, timeout=timeout, mouse_add=1, mouse_pop=3, mouse_stop=2)
	finally:
		plt.close(fig)

	if len(vertices) < 3:
		raise ValueError("At least 3 polygon points are required.")

	ny, nx = data.shape
	y_idx, x_idx = np.mgrid[0:ny, 0:nx]
	points = np.column_stack((x_idx.ravel(), y_idx.ravel()))
	return finite & MplPath(vertices).contains_points(points).reshape(data.shape)


def choose_background_region(data, draw_region=False, timeout=180):
	if draw_region:
		return draw_polygon_region(data, timeout=timeout)
	return np.isfinite(data)


def apply_region_mask(data, region_mask):
	region_data = np.full(data.shape, np.nan, dtype=float)
	region_data[region_mask] = data[region_mask]
	return region_data


def method1_learn_background_noise(hst_path, data, clip_sigma, rng_seed=0, signal_data=None):
	"""
	Method 1: estimate the background level robustly with the same median/MAD
	method used by create_artif's background-noise extraction.
	"""
	finite_data = data[np.isfinite(data)]
	if finite_data.size == 0:
		raise ValueError(f"No finite pixels found in reference HST image: {hst_path}")

	background_level = float(np.median(finite_data))
	mad = float(np.median(np.abs(finite_data - background_level)))
	robust_sigma = float(1.4826 * mad)
	if robust_sigma == 0.0:
		background_mask = np.isfinite(data)
	else:
		background_mask = np.isfinite(data) & (np.abs(data - background_level) <= clip_sigma * robust_sigma)

	noise_samples = data[background_mask] - background_level
	noise_samples = noise_samples[np.isfinite(noise_samples)]
	if noise_samples.size == 0:
		raise ValueError(f"Unable to extract background-noise samples from {hst_path}")

	signal_source = data if signal_data is None else signal_data
	signal_threshold = background_level + clip_sigma * robust_sigma
	signal_mask = np.isfinite(signal_source) & (signal_source > signal_threshold)

	return {
		"method": "method1_robust_median_mad",
		"background_region_pixels": int(background_mask.sum()),
		"background_level": background_level,
		"mad": mad,
		"robust_sigma_1p4826_mad": robust_sigma,
		"signal_threshold": float(signal_threshold),
		"signal_pixels": int(signal_mask.sum()),
		"noise_mean": float(np.mean(noise_samples)),
		"noise_std": float(np.std(noise_samples)),
		"captured_stdout": "",
		"mask": background_mask,
		"signal_mask": signal_mask,
		"noise_samples": noise_samples,
	}


def method2_direct_mean_std(data):
	"""Method 2: direct mean, median, and standard deviation in the selected region."""
	background_pixels = data[np.isfinite(data)]
	if background_pixels.size == 0:
		raise ValueError("No finite pixels found in selected background region.")

	background_mean = float(np.mean(background_pixels))
	background_median = float(np.median(background_pixels))
	background_level = background_median
	noise_samples = background_pixels - background_level
	return {
		"method": "method2_direct_region_stats",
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


def plot_histogram(method1, method2, output_path):
	import matplotlib.pyplot as plt

	fig, ax = plt.subplots(figsize=(9, 6))
	ax.hist(method1["noise_samples"], bins=180, alpha=0.60, density=True, label="Method 1 noise samples")
	ax.hist(method2["noise_samples"], bins=180, alpha=0.35, density=True, label="Method 2 noise samples")
	ax.axvline(0.0, color="black", linewidth=1.2, label="zero after background subtraction")
	ax.axvline(method1["robust_sigma_1p4826_mad"], color="tab:blue", linestyle="--", linewidth=1.3, label="Method 1 robust sigma")
	ax.axvline(-method1["robust_sigma_1p4826_mad"], color="tab:blue", linestyle="--", linewidth=1.3)
	ax.axvline(method2["noise_std"], color="tab:orange", linestyle=":", linewidth=1.8, label="Method 2 std")
	ax.axvline(-method2["noise_std"], color="tab:orange", linestyle=":", linewidth=1.8)
	ax.set_xlabel("Background-subtracted pixel value")
	ax.set_ylabel("Probability density")
	ax.set_title("Background Noise Distribution")
	ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
	ax.legend(fontsize=9)
	fig.tight_layout()
	fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)


def plot_image_diagnostics(data, day_code, region_mask, method1_mask, signal_mask, output_dir):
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
			"selected_background_region.png",
			region_mask.astype(float),
			f"{day_code} Selected background region",
			"gray",
			0.0,
			1.0,
		),
		(
			"method1_clipped_background_mask.png",
			method1_mask.astype(float),
			f"{day_code} Method 1 clipped background pixels",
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


def write_report(output_dir, hst_path, checks, method1, method2, finite_stats, histogram_path):
	rows = [
		{k: v for k, v in method1.items() if k not in {"mask", "signal_mask", "noise_samples", "captured_stdout"}},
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
		handle.write("\nMethod 1 captured output from learn_background_noise\n")
		handle.write(method1["captured_stdout"] + "\n")
		handle.write("\nInterpretation\n")
		handle.write(
			"Both methods start from the same selected background region. Method 1 uses the median "
			"as the background level, then MAD = median(|x - median|). "
			"For Gaussian noise, 1.4826*MAD estimates the standard deviation while being less sensitive "
			"to stars, comet signal, cosmic rays, and other outliers. It then clips to pixels within "
			"clip_sigma*robust_sigma before sampling noise.\n"
		)
		handle.write(
			"Method 2 computes direct mean, median, and standard deviation in the selected region. "
			"Its background_level is the median, while background_mean is included to show sensitivity "
			"to outlier tails and non-background contamination.\n\n"
		)
		handle.write(f"Summary CSV: {summary_csv}\n")
		handle.write(f"Histogram: {histogram_path}\n")
	return summary_csv, report_path


def main():
	parser = argparse.ArgumentParser(description="Compare robust and direct HST background/noise estimates.")
	parser.add_argument("--day-code", default=DEFAULT_DAY_CODE)
	parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
	parser.add_argument("--clip-sigma", type=float, default=3.0)
	parser.add_argument("--rng-seed", type=int, default=0)
	parser.add_argument(
		"--draw-region",
		action="store_true",
		help="Interactively draw a polygon for the star-free background region.",
	)
	parser.add_argument("--polygon-timeout", type=int, default=180)
	args = parser.parse_args()
	if not args.draw_region:
		matplotlib.use("Agg")

	if args.day_code not in day_hstfile_mapping:
		valid = ", ".join(sorted(day_hstfile_mapping))
		raise ValueError(f"Unknown day_code {args.day_code!r}. Valid options: {valid}")
	hst_path = os.path.join(HST_ROOT, day_hstfile_mapping[args.day_code])

	output_dir = Path(args.output_dir).expanduser().resolve()
	output_dir.mkdir(parents=True, exist_ok=True)

	data, header = load_hst_data(hst_path)
	checks = check_hst_data(data, header)
	finite_data = data[np.isfinite(data)]
	if finite_data.size == 0:
		raise ValueError(f"No finite pixels found in {hst_path}")

	region_mask = choose_background_region(data, args.draw_region, args.polygon_timeout)
	region_data = apply_region_mask(data, region_mask)
	method1 = method1_learn_background_noise(hst_path, region_data, args.clip_sigma, args.rng_seed, data)
	method2 = method2_direct_mean_std(region_data)
	finite_stats = all_finite_stats(data)

	histogram_path = output_dir / "background_noise_histogram.png"
	plot_histogram(method1, method2, histogram_path)
	diagnostic_paths = plot_image_diagnostics(data, args.day_code, region_mask, method1["mask"], method1["signal_mask"], output_dir)
	summary_csv, report_path = write_report(
		output_dir,
		hst_path,
		checks,
		method1,
		method2,
		finite_stats,
		histogram_path,
	)

	print(f"Summary CSV: {summary_csv}")
	print(f"Report: {report_path}")
	print(f"Histogram: {histogram_path}")
	for name, path in diagnostic_paths.items():
		print(f"{name}: {path}")


if __name__ == "__main__":
	main()
