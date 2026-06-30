"""Sweep first-derivative regularization for the scale-1 artificial image."""

from pathlib import Path

import fit_image_regularize_summary as fit
import plot_wrl_auto_summary_weighted as plot
from make_scale_step_wrl_montage import make_montage


ROOT = Path("/Users/linfel/um_research/didymos")
DAY_CODE = "day_64.44"
START = 370
STOP = 500
STEPS = (8, 4, 2, 1)
LAMBDA_FIRST_VALUES = (0.003, 0.01, 0.03, 0.08, 0.1, 0.13)

ARTIFICIAL_ROOT = ROOT / "test_tail_extraction" / f"{DAY_CODE}_artif_Noise_BGfixed"
OBSERVATION_FILE = ARTIFICIAL_ROOT / f"{DAY_CODE}_{START}-{STOP}_step1" / "I_artif_scale1.h5"
TRUE_REFERENCE = ARTIFICIAL_ROOT / f"{DAY_CODE}_{START}-{STOP}_step1" / "w_r.csv"
SIMULATION_DIR = ROOT / "data_high_longterm_snapshot_data" / f"{DAY_CODE}_interp"
ROI_FILE = ROOT / "test_tail_extraction" / DAY_CODE / "mask_auto" / "tail_mask_NuclRm.npy"
OUTPUT_ROOT = ARTIFICIAL_ROOT / "fits_regtest_scale1_logrSpacingConsider"


def lambda_label(value):
	return format(value, "g")


def main():
	fit.REGULARIZATION_MODE = "first_difference_log_weight"
	fit.REG_LAMBDA_SECOND = 0.0
	plot.TRUE_REFERENCE = str(TRUE_REFERENCE)

	for lambda_first in LAMBDA_FIRST_VALUES:
		fit.REG_LAMBDA_FIRST = lambda_first
		output_dir = OUTPUT_ROOT / f"fits_regtest_scale1_lam1_{lambda_label(lambda_first)}"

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
				save_fit_h5=False,
			)

		plot.process_base_dir(str(output_dir))

	make_montage(
		roi_dir=OUTPUT_ROOT,
		steps=(1, 2, 4, 8),
		output_name="wrl_lambda1_by_step_montage.png",
		tile_width=1200,
		tile_height=930,
		scale_glob="fits_regtest_scale1_lam1_*",
	)


if __name__ == "__main__":
	main()
