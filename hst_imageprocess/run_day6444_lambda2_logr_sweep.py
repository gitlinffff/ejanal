"""Sweep spacing-aware second-derivative regularization for HST day 64.44."""

from pathlib import Path

from PIL import Image, ImageDraw

import fit_image_regularize_summary as fit
import make_wrl_montage as montage
import plot_wrl_auto_summary_weighted as plot


ROOT = Path("/Users/linfel/um_research/didymos")
DAY_CODE = "day_64.44"
START = 370
STOPS = (480, 490, 500)
STEPS = (8, 4, 2, 1)
LAMBDA_FIRST = 0.02
LAMBDA_SECOND_VALUES = (0.0, 1e-8, 1e-7, 1e-6, 1e-5)
TILE_WIDTH = 1200
TILE_HEIGHT = 930

HST_FILE = ROOT / "hst_raw_JianyangLi" / fit.day_hstfile_mapping[DAY_CODE]
SIMULATION_DIR = ROOT / "data_high_longterm_snapshot_data" / f"{DAY_CODE}_interp"
ROI_FILE = ROOT / "longterm_anal" / DAY_CODE / "day_64.44_tail_mask_NuclRm.npy"
LONGTERM_DIR = ROOT / "longterm_anal"


def value_label(value):
	return format(value, "g")


def output_dir(lambda_second):
	return LONGTERM_DIR / (
		f"{DAY_CODE}_AutoMask_NuclRm_LogFit_Reg_"
		f"Lam1_{value_label(LAMBDA_FIRST)}_Lam2_{value_label(lambda_second)}"
	)


def make_lambda2_comparison():
	padding = 18
	title_height = 42
	steps = (1, 2, 4, 8)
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

			path = parent / f"{DAY_CODE}_{START}-500_step{step}" / "w_r.png"
			with Image.open(path) as image:
				resized = montage.resize_to_tile(image, TILE_WIDTH, TILE_HEIGHT)
			canvas.paste(
				resized,
				(
					x0 + (TILE_WIDTH - resized.width) // 2,
					y0 + title_height + (TILE_HEIGHT - resized.height) // 2,
				),
			)

	summary_dir = LONGTERM_DIR / (
		f"{DAY_CODE}_AutoMask_NuclRm_LogFit_Reg_"
		f"Lam1_{value_label(LAMBDA_FIRST)}_Lam2_Sweep"
	)
	summary_dir.mkdir(parents=True, exist_ok=True)
	path = summary_dir / "wrl_370-500_lambda2_by_step_montage.png"
	canvas.save(path)
	return path


def main():
	fit.REGULARIZATION_MODE = "both"
	fit.REG_LAMBDA_FIRST = LAMBDA_FIRST
	plot.TRUE_REFERENCE = None

	for lambda_second in LAMBDA_SECOND_VALUES:
		fit.REG_LAMBDA_SECOND = lambda_second
		parent = output_dir(lambda_second)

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

	print(f"Lambda2 comparison montage: {make_lambda2_comparison()}")


if __name__ == "__main__":
	main()
