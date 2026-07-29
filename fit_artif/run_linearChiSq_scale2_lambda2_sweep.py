"""Sweep second-derivative regularization for the artificial image."""
import csv
from pathlib import Path
 
import fit_image_regularize_summary as fit
import plot_wr_fit_slope as plot
from make_scale_step_wr_montage import make_montage


ROOT = Path("/Users/linfel/um_research/didymos")
DAY_CODE = "day_64.44"
START = 370
STOP = 500
STEPS = [2, 1]
LAMBDA_SECOND_VALUES = (0.0, 1e-5, 5e-5, 1e-4, 5e-4)
NOI = 2  # noise scale
SAVE_FIT_H5 = False

ARTIFICIAL_ROOT = ROOT / "test_tail_extraction" / f"{DAY_CODE}_artif_Noise_BGfixed_4"
OBSERVATION_FILE = ARTIFICIAL_ROOT / f"{DAY_CODE}_370-{STOP}_step1" / f"I_artif_scale{NOI}.fits"
TRUE_REFERENCE = ARTIFICIAL_ROOT / f"{DAY_CODE}_370-{STOP}_step1" / "w_r.csv"

SIMULATION_DIR = ROOT / "data_high_longterm_snapshot_data" / f"{DAY_CODE}_interp"

BG_ROI_ROOT = ROOT / "test_tail_extraction" / f"{DAY_CODE}_artif_Noise_BGfixed_4" / f"artif_scale{NOI}_bg_noise_dilate1_tailmask"
ROI_FILE = BG_ROI_ROOT / "method1_tail_mask_nucleus_removed.npy"
BG_NOISE_FILE = BG_ROI_ROOT / "background_noise_method_comparison.csv"

OUTPUT_ROOT = ARTIFICIAL_ROOT / f"fits_scale{NOI}_linearChiSq_lambda2_sweep_finer_dilate1"


def lambda_label(value):
	return format(value, "g")


def lambda2_folder_globs():
	return tuple(f"scale{NOI}_lam2_{lambda_label(value)}" for value in LAMBDA_SECOND_VALUES)


def get_sigma_bg(csv_file):
  with open(csv_file, newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
      if row["method"] == "method1_iterative_robust_median_mad":
        return float(row["noise_std"])

  raise ValueError(
    "Row 'method1_iterative_robust_median_mad' not found in "
    f"{csv_file}"
  )

def main():
	fit.REGULARIZATION_MODE = "second_difference_log_weight"
	fit.REG_LAMBDA_FIRST = 0.0
	plot.TRUE_REFERENCE = str(TRUE_REFERENCE)

	for lambda2 in LAMBDA_SECOND_VALUES:
		fit.REG_LAMBDA_SECOND = lambda2
		output_dir = OUTPUT_ROOT / f"scale{NOI}_lam2_{lambda_label(lambda2)}"

		for step in STEPS:
			fit.simple_run(
				day_code=DAY_CODE,
				HST_FILE=str(OBSERVATION_FILE),
				SIMU_DATA_DIR=str(SIMULATION_DIR),
				ROI_FILE=str(ROI_FILE),
				base_output=str(output_dir),
				start=START,
				stop=STOP,
				step=step,
				remark=f"step{step}",
				save_fit_h5=SAVE_FIT_H5,
				sigma_bg=get_sigma_bg(str(BG_NOISE_FILE)),
			)

		plot.process_base_dir(str(output_dir))

	make_montage(
		roi_dir=OUTPUT_ROOT,
		steps=STEPS[::-1],
		output_name="wr_lambda2_by_step_montage.png",
		tile_width=1200,
		tile_height=930,
		scale_glob=lambda2_folder_globs(),
	)


if __name__ == "__main__":
	main()
#	make_montage(
#		roi_dir=OUTPUT_ROOT,
#		steps=(1, 2, 4, 8),
#		output_name="wr_lambda2_by_step_montage.png",
#		tile_width=1200,
#		tile_height=930,
#		scale_glob=lambda2_folder_globs(),
#	)
