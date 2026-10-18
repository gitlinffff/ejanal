"""Sweep spacing-aware second-derivative regularization for HST day 64.44."""

import csv
from pathlib import Path

from PIL import Image, ImageDraw

import compare_hst_fit_tail_profiles as profile_compare
import fit_image_regularize_summary as fit
import make_wr_montage as montage
import plot_wr_fit_slope as powerlaw


ROOT = Path("/Users/linfel/um_research/didymos")
DAY_CODE = "day_131.29"
START = 320
STOPS = [500]
STEPS = [2, 1]
REG_MODE = "second_difference_log_weight"
LAMBDA_SECOND_VALUES = [0.0, 1e-5, 5e-5, 1e-4, 5e-4]
SAVE_FIT_H5 = True
TILE_WIDTH = 1200
TILE_HEIGHT = 930


HST_FILE = ROOT / "hst_raw_JianyangLi" / fit.day_hstfile_mapping[DAY_CODE]
SIMULATION_DIR = ROOT / "data_high_longterm_snapshot_data" / f"{DAY_CODE}_interp"

BG_ROI_ROOT = ROOT / "hst_noise_analysis" / f"{DAY_CODE}_bg_noise_dilate1_tailmask_new"
ROI_FILE = BG_ROI_ROOT / "method1_tail_mask_nucleus_removed.npy"
BG_NOISE_FILE = BG_ROI_ROOT / "background_noise_method_comparison.csv"

LONGTERM_DIR = ROOT / "longterm_anal"
SWEEP_DIR = LONGTERM_DIR / f"{DAY_CODE}_dilate1_LinearChi2_Lam2_Sweep"


def value_label(value):
	return format(value, "g")


def output_dir(lambda_second):
	return SWEEP_DIR / f"Lam2_{value_label(lambda_second)}"


def get_sigma_bg(csv_file):
	with open(csv_file, newline="", encoding="utf-8") as handle:
		for row in csv.DictReader(handle):
			if row["method"] == "method1_iterative_robust_median_mad":
				return float(row["noise_std"])

	raise ValueError(
		"Row 'method1_iterative_robust_median_mad' not found in "
		f"{csv_file}"
	)


def make_lambda2_comparison(stop):
	padding = 18
	title_height = 42
	steps = STEPS[::-1]
	font = montage.load_font(30)
	canvas = Image.new(
		"RGB",
		(
			len(steps) * (TILE_WIDTH + padding) + padding,
			len(LAMBDA_SECOND_VALUES) * (TILE_HEIGHT + title_height + padding) + padding,
		),
		"white",
	)
	draw = ImageDraw.Draw(canvas)

	for row, value in enumerate(LAMBDA_SECOND_VALUES):
		parent = output_dir(value)
		for col, step in enumerate(steps):
			x0 = padding + col * (TILE_WIDTH + padding)
			y0 = padding + row * (TILE_HEIGHT + title_height + padding)
			label = f"lambda2={value_label(value)}  step{step}" if col == 0 else f"step{step}"
			draw.text((x0, y0), label, font=font, fill=(0, 0, 0))
			path = parent / f"{DAY_CODE}_{START}-{stop}_step{step}" / "w_r.png"
			with Image.open(path) as image:
				resized = montage.resize_to_tile(image, TILE_WIDTH, TILE_HEIGHT)
			canvas.paste(
				resized,
				(
					x0 + (TILE_WIDTH - resized.width) // 2,
					y0 + title_height + (TILE_HEIGHT - resized.height) // 2,
				),
			)

	SWEEP_DIR.mkdir(parents=True, exist_ok=True)
	path = SWEEP_DIR / f"wr_{START}-{stop}_lambda2_by_step_montage.png"
	canvas.save(path)
	return path


def main():
	fit.REGULARIZATION_MODE = REG_MODE
	powerlaw.TRUE_REFERENCE = None
	SWEEP_DIR.mkdir(parents=True, exist_ok=True)
	sigma_bg = get_sigma_bg(str(BG_NOISE_FILE))
	observation_data = fit.load_observation_image(
		str(HST_FILE), DAY_CODE, "intensity", str(SWEEP_DIR)
	)
	_, x_km, y_km, _, _ = observation_data
	profile_context = profile_compare.prepare_profile_context(
		DAY_CODE,
		root=ROOT,
		hst_file=HST_FILE,
		roi_file=ROI_FILE,
		bg_noise_file=BG_NOISE_FILE,
		hst_data=observation_data[0],
	)
	summary_rows = {value: [] for value in LAMBDA_SECOND_VALUES}

	# Each distinct basis selection is projected once, then reused by every lambda and
	# by the immediate smooth-power-law reconstruction.
	for step in STEPS:
		for stop in STOPS:
			run_numbers = range(START, stop + 1, step)
			simulation_data = fit.process_simu_intensity(
				str(SIMULATION_DIR), run_numbers, x_km, y_km, return_count_maps=True
			)
			sim_stack, radius, _, _ = simulation_data

			for lambda_second in LAMBDA_SECOND_VALUES:
				fit.REG_LAMBDA_SECOND = lambda_second
				parent = output_dir(lambda_second)
				run = fit.simple_run(
					day_code=DAY_CODE,
					HST_FILE=str(HST_FILE),
					SIMU_DATA_DIR=str(SIMULATION_DIR),
					ROI_FILE=str(ROI_FILE),
					base_output=str(parent),
					start=START,
					stop=stop,
					step=step,
					remark=f"step{step}",
					save_fit_h5=SAVE_FIT_H5,
					sigma_bg=sigma_bg,
					observation_data=observation_data,
					simulation_data=simulation_data,
				)
				row = powerlaw.fit_and_synthesize_powerlaw(
					run["output_dir"], sim_stack, radius, run["pixel_km"]
				)
				if row is not None:
					try:
						outputs = profile_compare.compare_tail_profiles(
							profile_context,
							Path(run["output_dir"]) / "I_fit.h5",
							Path(run["output_dir"]) / powerlaw.POWERLAW_IMAGE_FILENAME,
						)
						row.update(outputs)
					except Exception as exc:
						print(f"Warning: tail-profile comparison skipped for {run['output_dir']}: {exc}")
						profile_compare.update_profile_summary(
							run["output_dir"], {"status": "failed", "message": str(exc)}
						)
					summary_rows[lambda_second].append(row)

	for lambda_second in LAMBDA_SECOND_VALUES:
		parent = output_dir(lambda_second)
		powerlaw.save_summary_rows(str(parent), summary_rows[lambda_second])
		montage.process_parent(parent, TILE_WIDTH, TILE_HEIGHT)

	for stop in STOPS:
		print(f"Lambda2 comparison montage: {make_lambda2_comparison(stop)}")


if __name__ == "__main__":
	main()
