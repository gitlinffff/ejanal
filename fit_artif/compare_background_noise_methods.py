import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.io import fits


SCRIPT_DIR = Path(__file__).resolve().parent
EJANAL_DIR = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
	sys.path.insert(0, str(SCRIPT_DIR))
if str(EJANAL_DIR) not in sys.path:
	sys.path.insert(0, str(EJANAL_DIR))

from create_artif import extract_background_noise


DEFAULT_HST_PATH = "/Users/linfel/didymos/hst_raw_JianyangLi/16674/stack_31_long.fits"
DEFAULT_OUTPUT_DIR ="/Users/linfel/didymos/test_tail_extraction/background_noise_compare_1"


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


def method1_learn_background_noise(hst_path, data, clip_sigma, rng_seed=0):
	"""
	Method 1: use create_artif's robust background/noise extractor and report the
	median/MAD statistics used by that implementation.
	"""
	stats, noise_samples = extract_background_noise(hst_path, clip_sigma)
	background_level = stats["background_level"]
	mad = stats["mad"]
	robust_sigma = stats["robust_sigma"]

	return {
		"method": "method1_robust_median_mad",
		"background_region_pixels": stats["background_region_pixels"],
		"background_level": background_level,
		"mad": mad,
		"robust_sigma_1p4826_mad": robust_sigma,
		"noise_mean": stats["noise_sample_mean"],
		"noise_std": stats["noise_sample_std"],
		"captured_stdout": "",
		"mask": stats["background_mask"],
		"noise_samples": noise_samples,
	}


def method2_direct_mean_std(data, background_mask):
	"""Method 2: arithmetic mean and standard deviation inside the background region."""
	background_pixels = data[background_mask]
	background_level = float(np.mean(background_pixels))
	noise_samples = background_pixels - background_level
	return {
		"method": "method2_direct_mean_std",
		"background_region_pixels": int(background_pixels.size),
		"background_level": background_level,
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


def plot_image_diagnostics(data, background_mask, output_dir):
	finite = np.isfinite(data)
	positive = finite & (data > 0.0)
	log_data = np.full(data.shape, np.nan, dtype=float)
	log_data[positive] = np.log10(data[positive])

	plots = [
		(
			"original_hst_log10_finite_positive.png",
			log_data,
			"Original HST data, log10(finite positive pixels)",
			"cividis",
			None,
			None,
		),
		(
			"background_mask.png",
			background_mask.astype(float),
			"Background mask used for comparison",
			"gray",
			0.0,
			1.0,
		),
		(
			"nan_pixels.png",
			np.isnan(data).astype(float),
			"NaN pixels",
			"gray",
			0.0,
			1.0,
		),
		(
			"negative_pixels.png",
			(finite & (data < 0.0)).astype(float),
			"Negative finite pixels",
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
		fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.1)
		plt.close(fig)
		output_paths[filename] = path
	return output_paths


def write_report(output_dir, hst_path, checks, method1, method2, finite_stats, histogram_path):
	rows = [
		{k: v for k, v in method1.items() if k not in {"mask", "noise_samples", "captured_stdout"}},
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
			"Method 1 uses the median as the background level, then MAD = median(|x - median|). "
			"For Gaussian noise, 1.4826*MAD estimates the standard deviation while being less sensitive "
			"to stars, comet signal, cosmic rays, and other outliers. It then clips to pixels within "
			"clip_sigma*robust_sigma before sampling noise.\n"
		)
		handle.write(
			"Method 2 uses the arithmetic mean and standard deviation in the same clipped background "
			"region. It is simpler, but the standard deviation is more sensitive to outlier tails and "
			"non-background contamination.\n\n"
		)
		handle.write(f"Summary CSV: {summary_csv}\n")
		handle.write(f"Histogram: {histogram_path}\n")
	return summary_csv, report_path


def main():
	parser = argparse.ArgumentParser(description="Compare robust and direct HST background/noise estimates.")
	parser.add_argument("--hst-path", default=DEFAULT_HST_PATH)
	parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
	parser.add_argument("--clip-sigma", type=float, default=3.0)
	parser.add_argument("--rng-seed", type=int, default=0)
	args = parser.parse_args()

	output_dir = Path(args.output_dir).expanduser().resolve()
	output_dir.mkdir(parents=True, exist_ok=True)

	data, header = load_hst_data(args.hst_path)
	checks = check_hst_data(data, header)
	finite_data = data[np.isfinite(data)]
	if finite_data.size == 0:
		raise ValueError(f"No finite pixels found in {args.hst_path}")

	method1 = method1_learn_background_noise(args.hst_path, data, args.clip_sigma, args.rng_seed)
	method2 = method2_direct_mean_std(data, method1["mask"])
	finite_stats = all_finite_stats(data)

	histogram_path = output_dir / "background_noise_histogram.png"
	plot_histogram(method1, method2, histogram_path)
	diagnostic_paths = plot_image_diagnostics(data, method1["mask"], output_dir)
	summary_csv, report_path = write_report(
		output_dir,
		args.hst_path,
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
