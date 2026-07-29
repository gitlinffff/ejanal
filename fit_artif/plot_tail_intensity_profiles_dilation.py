import argparse
import glob
import json
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib
import numpy as np
import pandas as pd

DEFAULT_INPUT_GLOB = (
	"/Users/linfel/didymos/hst_noise_analysis/"
	"day_64.44_bg_noise_tailmask_dilation*/method1_tail_intensity_profile.csv"
)
DEFAULT_OUTPUT = (
	"/Users/linfel/didymos/hst_noise_analysis/"
	"day_64.44_tail_intensity_profiles_dilation_comparison.png"
)
METADATA_COLUMNS = ("background_level", "noise_std", "nucleus_radius_px")


def dilation_number(profile_path):
	match = re.search(r"dilat(?:e|ion)(\d+)", str(profile_path.parent))
	if match is None:
		raise ValueError(f"Cannot determine dilation number from {profile_path}")
	return int(match.group(1))


def load_profile(profile_path):
	"""Load a profile, with a fallback for CSVs created before metadata columns."""
	profile = pd.read_csv(profile_path)
	if all(column in profile for column in METADATA_COLUMNS):
		return profile

	summary = pd.read_csv(profile_path.parent / "background_noise_method_comparison.csv")
	method1 = summary.loc[summary["method"] == "method1_iterative_robust_median_mad"]
	if method1.empty:
		raise ValueError(f"Method 1 summary is missing beside {profile_path}")
	with open(profile_path.parent / "method1_tail_mask_metadata.json", encoding="utf-8") as handle:
		tail_metadata = json.load(handle)

	profile["background_level"] = float(method1.iloc[0]["background_level"])
	profile["noise_std"] = float(method1.iloc[0]["noise_std"])
	profile["nucleus_radius_px"] = float(tail_metadata["nucleus_radius_px"])
	return profile


def plot_profiles(profile_paths, output_path):
	import matplotlib.pyplot as plt

	if not profile_paths:
		raise ValueError("At least one profile CSV file is required")
	profiles = [(dilation_number(path), load_profile(path)) for path in profile_paths]
	profiles.sort(key=lambda item: item[0])
	reference = profiles[0][1].iloc[0]
	background_level = float(reference["background_level"])
	noise_std = float(reference["noise_std"])
	nucleus_radius = float(reference["nucleus_radius_px"])

	for _, profile in profiles[1:]:
		values = profile.iloc[0]
		for column, reference_value in (
			("background_level", background_level),
			("noise_std", noise_std),
			("nucleus_radius_px", nucleus_radius),
		):
			if not np.isclose(float(values[column]), reference_value):
				raise ValueError(f"{column} differs across input profiles")

	upper_noise = background_level + noise_std
	if upper_noise <= 0.0:
		raise ValueError("background_level + noise_std must be positive for a loglog plot")
	positive_anchor = background_level if background_level > 0.0 else upper_noise
	plotting_floor = max(np.finfo(float).tiny, 0.1 * positive_anchor)
	lower_noise = max(background_level - noise_std, plotting_floor)
	background_plot = max(background_level, plotting_floor)

	colors = plt.get_cmap("viridis")(np.linspace(0.12, 0.88, len(profiles)))
	fig, ax = plt.subplots(figsize=(9, 5.5))
	for (dilation, profile), color in zip(profiles, colors):
		valid = (
			(profile["pixel_count"] > 0)
			& np.isfinite(profile["length_center_px"])
			& np.isfinite(profile["mean_intensity"])
			& (profile["mean_intensity"] > 0.0)
		)
		x_values = profile.loc[valid, "length_center_px"]
		y_values = profile.loc[valid, "mean_intensity"]
		ax.loglog(
			x_values,
			y_values,
			color=color,
			linewidth=1.4,
			marker="o",
			markersize=3.0,
			markeredgewidth=0.0,
			markevery=max(1, len(x_values) // 80),
			label=f"Dilation {dilation}",
			zorder=3,
		)

	ax.axhspan(
		lower_noise,
		upper_noise,
		color="#7f8c8d",
		alpha=0.18,
		label=r"Background $\pm 1\sigma$",
		zorder=0,
	)
	for boundary in (lower_noise, upper_noise):
		ax.axhline(boundary, color="#7f8c8d", linewidth=0.8, linestyle=":", alpha=0.8, zorder=1)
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
	ax.set_title("Tail Intensity Profiles")
	ax.grid(True, which="major", color="0.85", linewidth=0.7, alpha=0.8)
	ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=9)
	fig.tight_layout()

	output_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)
	return output_path


def parse_args():
	parser = argparse.ArgumentParser(description="Compare tail profiles from one or more dilation settings.")
	parser.add_argument(
		"--input-glob",
		nargs="+",
		default=[DEFAULT_INPUT_GLOB],
		help="One or more profile paths or glob patterns.",
	)
	parser.add_argument("--output", default=DEFAULT_OUTPUT)
	return parser.parse_args()


def main():
	args = parse_args()
	matplotlib.use("Agg")
	profile_paths = sorted({
		Path(path)
		for pattern in args.input_glob
		for path in glob.glob(os.path.expanduser(pattern))
	})
	if not profile_paths:
		raise ValueError(f"No profile CSV files matched {args.input_glob!r}")
	print(profile_paths)
	output_path = plot_profiles(profile_paths, Path(args.output).expanduser().resolve())
	print(f"Comparison plot: {output_path}", flush=True)


if __name__ == "__main__":
	main()
