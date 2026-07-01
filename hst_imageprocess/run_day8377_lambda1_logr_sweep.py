"""Sweep spacing-aware first-derivative regularization for HST day 83.77."""

from pathlib import Path

from PIL import Image, ImageDraw

import fit_image_regularize_summary as fit
import make_wr_montage as montage
import plot_wr_auto_summary_weighted as plot


ROOT = Path("/Users/linfel/um_research/didymos")
DAY_CODE = "day_131.29"
START = 345
STOPS = (480, 490, 500)
STEPS = (8, 4, 2, 1)
LAMBDA_FIRST_VALUES = (0.02, 0.03, 0.05, 0.08, 0.1, 0.13)
TILE_WIDTH = 1200
TILE_HEIGHT = 930

HST_FILE = ROOT / "hst_raw_JianyangLi" / fit.day_hstfile_mapping[DAY_CODE]
SIMULATION_DIR = ROOT / "data_high_longterm_snapshot_data" / f"{DAY_CODE}_interp"
ROI_FILE = ROOT / "longterm_anal" / DAY_CODE / "mask_auto" / f"{DAY_CODE}_tail_mask_NuclRm.npy"
LONGTERM_DIR = ROOT / "longterm_anal"


def lambda_label(value):
	return format(value, "g")


def output_dir(value):
	return LONGTERM_DIR / f"{DAY_CODE}_AutoMask_NuclRm_LogFit_Reg_Lam1_{lambda_label(value)}"


def make_lambda_comparison(stop):
	padding = 18
	title_height = 42
	steps = (1, 2, 4, 8)
	font = montage.load_font(30)
	canvas = Image.new(
		"RGB",
		(len(steps) * (TILE_WIDTH + padding) + padding,
		 len(LAMBDA_FIRST_VALUES) * (TILE_HEIGHT + title_height + padding) + padding),
		"white",
	)
	draw = ImageDraw.Draw(canvas)

	for row, value in enumerate(LAMBDA_FIRST_VALUES):
		parent = output_dir(value)
		for col, step in enumerate(steps):
			x0 = padding + col * (TILE_WIDTH + padding)
			y0 = padding + row * (TILE_HEIGHT + title_height + padding)
			label = f"lambda1={lambda_label(value)}  step{step}" if col == 0 else f"step{step}"
			draw.text((x0, y0), label, font=font, fill=(0, 0, 0))
			path = parent / f"{DAY_CODE}_{START}-{stop}_step{step}" / "w_r.png"
			with Image.open(path) as image:
				resized = montage.resize_to_tile(image, TILE_WIDTH, TILE_HEIGHT)
			canvas.paste(
				resized,
				(x0 + (TILE_WIDTH - resized.width) // 2,
				 y0 + title_height + (TILE_HEIGHT - resized.height) // 2),
			)

	summary_dir = LONGTERM_DIR / f"{DAY_CODE}_AutoMask_NuclRm_LogFit_Reg_Lam1_Sweep"
	summary_dir.mkdir(parents=True, exist_ok=True)
	path = summary_dir / f"wr_{START}-{stop}_lambda1_by_step_montage.png"
	canvas.save(path)
	return path


def main():
	fit.REGULARIZATION_MODE = "first_difference_log_weight"
	fit.REG_LAMBDA_SECOND = 0.0
	plot.TRUE_REFERENCE = None

	for value in LAMBDA_FIRST_VALUES:
		fit.REG_LAMBDA_FIRST = value
		parent = output_dir(value)

		for step in STEPS:
			for stop in STOPS:
				fit.simple_run(
					day_code=DAY_CODE,
					HST_FILE=str(HST_FILE),
					SIMU_DATA_DIR=str(SIMULATION_DIR),
					ROI_FILE=str(ROI_FILE),
					base_output=str(parent),
					start=START,
					stop=stop,
					step=step,
					remark=f"step{step}",
					save_fit_h5=False,
				)

		plot.process_base_dir(str(parent))
		montage.process_parent(parent, TILE_WIDTH, TILE_HEIGHT)

	for stop in STOPS:
		print(f"Lambda comparison montage: {make_lambda_comparison(stop)}")


if __name__ == "__main__":
	main()
