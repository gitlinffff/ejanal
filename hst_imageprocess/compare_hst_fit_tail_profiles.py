"""Compare HST, fitted-weight, and smooth-power-law tail intensity profiles."""

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import h5py
import matplotlib
import numpy as np
from astropy.io import fits

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
FIT_ARTIF_DIR = SCRIPT_DIR.parent / "fit_artif"
if str(FIT_ARTIF_DIR) not in sys.path:
	sys.path.insert(0, str(FIT_ARTIF_DIR))

from background_noise_iterate import collapse_tail_mask_to_profile
from coordinates import day_hstfile_mapping


DEFAULT_ROOT = Path(__file__).resolve().parents[4]
BACKGROUND_METHOD = "method1_iterative_robust_median_mad"


def load_hst_image(path):
	with fits.open(path) as hdul:
		return np.asarray(hdul[0].data, dtype=float)


def load_fit_image(path, dataset):
	with h5py.File(path, "r") as handle:
		if dataset not in handle:
			raise KeyError(f"Dataset {dataset!r} not found in {path}")
		return np.asarray(handle[dataset], dtype=float)


def load_background_noise(path):
	with open(path, newline="", encoding="utf-8") as handle:
		for row in csv.DictReader(handle):
			if row["method"] == BACKGROUND_METHOD:
				return float(row["background_level"]), float(row["noise_std"])
	raise ValueError(f"Method {BACKGROUND_METHOD!r} not found in {path}")


def load_metadata(path):
	with open(path, encoding="utf-8") as handle:
		metadata = json.load(handle)
	required = {"nucleus_x", "nucleus_y", "nucleus_radius_px", "tail_angle_deg", "tail_length_px"}
	missing = required.difference(metadata)
	if missing:
		raise ValueError(f"Missing metadata fields in {path}: {', '.join(sorted(missing))}")
	return metadata


def load_roi(path, image_shape):
	roi = np.load(path)
	if roi.ndim == 1 and roi.size == np.prod(image_shape):
		roi = roi.reshape(image_shape)
	if roi.shape != image_shape:
		raise ValueError(f"ROI shape {roi.shape} does not match image shape {image_shape}")
	return roi.astype(bool, copy=False)


def save_comparison_csv(
	hst_profile, fit_profile, powerlaw_profile, background_level, noise_std, nucleus_radius, path
):
	comparison = hst_profile[
		["length_bin_start_px", "length_bin_end_px", "length_center_px"]
	].copy()
	comparison["hst_pixel_count"] = hst_profile["pixel_count"]
	comparison["fit_pixel_count"] = fit_profile["pixel_count"]
	comparison["powerlaw_pixel_count"] = powerlaw_profile["pixel_count"]
	comparison["hst_mean_intensity"] = hst_profile["mean_intensity"]
	comparison["fit_mean_intensity"] = fit_profile["mean_intensity"]
	comparison["powerlaw_mean_intensity"] = powerlaw_profile["mean_intensity"]
	comparison["log10_hst_mean_intensity"] = hst_profile["log10_mean_intensity"]
	comparison["log10_fit_mean_intensity"] = fit_profile["log10_mean_intensity"]
	comparison["log10_powerlaw_mean_intensity"] = powerlaw_profile["log10_mean_intensity"]
	comparison["background_level"] = background_level
	comparison["noise_std"] = noise_std
	comparison["nucleus_radius_px"] = nucleus_radius
	comparison.to_csv(path, index=False)


def plot_profiles(
	hst_profile,
	fit_profile,
	powerlaw_profile,
	background_level,
	noise_std,
	nucleus_radius,
	day_code,
	output_path,
	log_x=False,
):
	upper_noise = background_level + noise_std
	if upper_noise <= 0.0:
		raise ValueError("background_level + noise_std must be positive for a log plot")
	positive_anchor = background_level if background_level > 0.0 else upper_noise
	plotting_floor = max(np.finfo(float).tiny, 0.1 * positive_anchor)
	lower_noise = max(background_level - noise_std, plotting_floor)
	background_plot = max(background_level, plotting_floor)

	fig, ax = plt.subplots(figsize=(9, 5.5))
	styles = (
		(hst_profile, "HST observation", "#2166ac", "-"),
		(fit_profile, "Original fitted weights", "#b2182b", "--"),
		(powerlaw_profile, "Smooth power-law weights", "#1b7837", "-."),
	)
	for profile, label, color, linestyle in styles:
		ax.plot(
			profile["length_center_px"],
			profile["mean_intensity"],
			color=color,
			linestyle=linestyle,
			linewidth=1.6,
			label=label,
			zorder=3,
		)

	if log_x:
		ax.set_xscale("log")
	ax.set_yscale("log")
	ax.axhspan(
		lower_noise,
		upper_noise,
		color="#7f8c8d",
		alpha=0.18,
		label=r"Background noise $\pm 1\sigma$",
		zorder=0,
	)
	for boundary in (lower_noise, upper_noise):
		ax.axhline(boundary, color="#7f8c8d", linewidth=0.8, linestyle=":", alpha=0.8)
	ax.axhline(
		background_plot,
		color="#d95f02",
		linewidth=1.3,
		linestyle="--",
		label="Background level",
		zorder=2,
	)
	ax.axvline(
		nucleus_radius,
		color="#7b3294",
		linewidth=1.4,
		linestyle="-.",
		label=f"Nucleus radius ({nucleus_radius:.1f} px)",
		zorder=2,
	)
	ax.set_xlabel("Tail Length from Nucleus [Pixels]")
	ax.set_ylabel(r"Brightness [$W\,m^{-2}\,\mu m^{-1}\,sr^{-1}$]")
	ax.set_title(f"{day_code} HST, original-fit, and power-law tail profiles")
	ax.grid(True, which="major", color="0.85", linewidth=0.7, alpha=0.8)
	ax.legend(frameon=True, framealpha=0.92, fontsize=9)
	fig.tight_layout()
	fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)


def prepare_profile_context(
	day_code,
	root=DEFAULT_ROOT,
	hst_file=None,
	roi_file=None,
	bg_noise_file=None,
	metadata_file=None,
	hst_data=None,
	bin_width=1.0,
):
	"""Load invariant HST, ROI, background, and tail-geometry inputs once."""
	root = Path(root).expanduser().resolve()
	bg_roi_root = root / "hst_noise_analysis" / f"{day_code}_bg_noise_dilate1_tailmask_new"
	hst_path = Path(hst_file or root / "hst_raw_JianyangLi" / day_hstfile_mapping[day_code]).expanduser().resolve()
	roi_path = Path(roi_file or bg_roi_root / "method1_tail_mask_nucleus_removed.npy").expanduser().resolve()
	bg_path = Path(bg_noise_file or roi_path.parent / "background_noise_method_comparison.csv").expanduser().resolve()
	metadata_path = Path(metadata_file or roi_path.parent / "method1_tail_mask_metadata.json").expanduser().resolve()
	hst_data = load_hst_image(hst_path) if hst_data is None else np.asarray(hst_data, dtype=float)
	if hst_data.ndim != 2:
		raise ValueError(f"HST data must be 2D, not shape {hst_data.shape}")
	roi = load_roi(roi_path, hst_data.shape)
	metadata = load_metadata(metadata_path)
	background_level, noise_std = load_background_noise(bg_path)
	return {
		"day_code": day_code,
		"hst_data": hst_data,
		"roi": roi,
		"metadata": metadata,
		"hst_profile": collapse_tail_mask_to_profile(hst_data, roi, metadata, bin_width),
		"background_level": background_level,
		"noise_std": noise_std,
		"nucleus_radius": float(metadata["nucleus_radius_px"]),
		"bin_width": bin_width,
		"hst_path": hst_path,
		"roi_path": roi_path,
		"bg_path": bg_path,
		"metadata_path": metadata_path,
	}


def update_profile_summary(output_dir, values):
	"""Replace the tail-profile section in an existing per-run fit summary."""
	path = Path(output_dir) / "fit_summary.txt"
	if not path.exists():
		return
	marker = "\nTail Profile Comparison\n"
	text = path.read_text(encoding="utf-8").split(marker, 1)[0].rstrip()
	lines = ["", "", "Tail Profile Comparison", "-----------------------"]
	lines.extend(f"{key}: {value}" for key, value in values.items())
	path.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")


def compare_tail_profiles(
	context,
	fit_image,
	powerlaw_fit_image=None,
	output_dir=None,
	fit_dataset="intensity",
	log_x=False,
):
	"""Create the three-profile CSV and plot for one fitted-image directory."""
	fit_path = Path(fit_image).expanduser().resolve()
	powerlaw_path = Path(powerlaw_fit_image or fit_path.with_name("I_fit_powerlaw.h5")).expanduser().resolve()
	output_dir = Path(output_dir or fit_path.parent).expanduser().resolve()
	output_dir.mkdir(parents=True, exist_ok=True)

	fit_data = load_fit_image(fit_path, fit_dataset)
	powerlaw_data = load_fit_image(powerlaw_path, fit_dataset)
	hst_shape = context["hst_data"].shape
	if fit_data.shape != hst_shape or powerlaw_data.shape != hst_shape:
		raise ValueError(
			f"Image shapes must match HST {hst_shape}; got {fit_data.shape} and {powerlaw_data.shape}"
		)

	collapse_args = (context["roi"], context["metadata"], context["bin_width"])
	fit_profile = collapse_tail_mask_to_profile(fit_data, *collapse_args)
	powerlaw_profile = collapse_tail_mask_to_profile(powerlaw_data, *collapse_args)
	xscale = "logx" if log_x else "linearx"
	csv_path = output_dir / "tail_intensity_profile_hst_vs_fit_vs_powerlaw.csv"
	plot_path = output_dir / f"tail_intensity_profile_hst_vs_fit_vs_powerlaw_{xscale}_logy.png"
	save_comparison_csv(
		context["hst_profile"],
		fit_profile,
		powerlaw_profile,
		context["background_level"],
		context["noise_std"],
		context["nucleus_radius"],
		csv_path,
	)
	plot_profiles(
		context["hst_profile"],
		fit_profile,
		powerlaw_profile,
		context["background_level"],
		context["noise_std"],
		context["nucleus_radius"],
		context["day_code"],
		plot_path,
		log_x,
	)
	outputs = {
		"profile_csv": csv_path,
		"profile_plot": plot_path,
		"powerlaw_fit_image": powerlaw_path,
	}
	update_profile_summary(output_dir, {"status": "success", **outputs})
	return outputs


def parse_args():
	parser = argparse.ArgumentParser(
		description="Compare ROI-collapsed HST, original-fit, and power-law tail profiles."
	)
	parser.add_argument("--day-code", required=True, choices=sorted(day_hstfile_mapping))
	parser.add_argument("--fit-image", required=True, type=Path, help="Path to I_fit.h5.")
	parser.add_argument(
		"--powerlaw-fit-image",
		type=Path,
		help="Path to I_fit_powerlaw.h5 (default: beside I_fit.h5).",
	)
	parser.add_argument("--roi-file", type=Path, help="Override the derived tail ROI .npy file.")
	parser.add_argument("--hst-file", type=Path, help="Override the HST FITS file selected by day code.")
	parser.add_argument("--bg-noise-file", type=Path, help="Override the background/noise CSV.")
	parser.add_argument("--metadata-file", type=Path, help="Override the tail metadata JSON.")
	parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help=f"Data root (default: {DEFAULT_ROOT}).")
	parser.add_argument("--output-dir", type=Path, help="Output directory (default: fitted-image directory).")
	parser.add_argument("--fit-dataset", default="intensity", help="HDF5 fitted-image dataset name.")
	parser.add_argument("--bin-width", type=float, default=1.0, help="Tail-axis bin width in pixels.")
	parser.add_argument("--log-x", action="store_true", help="Use a logarithmic tail-length axis.")
	return parser.parse_args()


def main():
	args = parse_args()
	fit_path = args.fit_image.expanduser().resolve()
	context = prepare_profile_context(
		args.day_code,
		root=args.root,
		hst_file=args.hst_file,
		roi_file=args.roi_file,
		bg_noise_file=args.bg_noise_file,
		metadata_file=args.metadata_file,
		bin_width=args.bin_width,
	)
	outputs = compare_tail_profiles(
		context,
		fit_path,
		powerlaw_fit_image=args.powerlaw_fit_image,
		output_dir=args.output_dir,
		fit_dataset=args.fit_dataset,
		log_x=args.log_x,
	)

	for label, path in (
		("HST FITS", context["hst_path"]),
		("Fitted image", fit_path),
		("Power-law fitted image", outputs["powerlaw_fit_image"]),
		("ROI", context["roi_path"]),
		("Background/noise", context["bg_path"]),
		("Tail metadata", context["metadata_path"]),
		("Profile CSV", outputs["profile_csv"]),
		("Comparison plot", outputs["profile_plot"]),
	):
		print(f"{label}: {path}")


if __name__ == "__main__":
	main()
"""
Basic usage:
python compare_hst_fit_tail_profiles.py \
  --day-code day_64.44 \
  --fit-image /Users/linfel/um_research/didymos/longterm_anal/day_64.44_dilate1_LinearChi2_Lam2_Sweep/Lam2_0.0005/day_64.44_370-500_step1/I_fit.h5

For nonstandard paths:
python compare_hst_fit_tail_profiles.py \
  --day-code day_64.44 \
  --fit-image /path/to/I_fit.h5 \
  --roi-file /path/to/method1_tail_mask_nucleus_removed.npy \
  --bg-noise-file /path/to/background_noise_method_comparison.csv \
  --metadata-file /path/to/method1_tail_mask_metadata.json \
  --output-dir /path/to/output
"""
