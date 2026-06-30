"""Compare auto and polyclip masks across artificial-image noise levels."""

from pathlib import Path

import fit_image_regularize_summary as fit
import plot_wrl_auto_summary_weighted as plot
from make_scale_step_wrl_montage import make_montage


ROOT = Path("/Users/linfel/um_research/didymos")
DAY_CODE = "day_64.44"
START = 370
STOP = 500
STEPS = (8, 4, 2, 1)
SCALES = range(6)

ARTIFICIAL_ROOT = ROOT / "test_tail_extraction" / f"{DAY_CODE}_artif_Noise_BGfixed"
DATA_DIR = ARTIFICIAL_ROOT / f"{DAY_CODE}_{START}-{STOP}_step1"
SIMULATION_DIR = ROOT / "data_high_longterm_snapshot_data" / f"{DAY_CODE}_interp"
TRUE_REFERENCE = DATA_DIR / "w_r.csv"
OUTPUT_ROOT = ARTIFICIAL_ROOT / "fits_regularized_logr_lam1_0.02"
ROI_FILES = {
	"auto_mask": ROOT / "test_tail_extraction" / DAY_CODE / "mask_auto" / "tail_mask_NuclRm.npy",
	"polygon_mask": ROOT / "test_tail_extraction" / DAY_CODE / "mask_polyclip" / "tail_mask_polyclip.npy",
}


def main():
	fit.REGULARIZATION_MODE = "first_difference_log_weight"
	fit.REG_LAMBDA_FIRST = 0.02
	fit.REG_LAMBDA_SECOND = 0.0
	plot.TRUE_REFERENCE = str(TRUE_REFERENCE)

	for roi_name, roi_file in ROI_FILES.items():
		roi_output = OUTPUT_ROOT / roi_name

		for scale in SCALES:
			scale_output = roi_output / f"artif_scale{scale}"
			observation_file = DATA_DIR / f"I_artif_scale{scale}.h5"

			for step in STEPS:
				fit.simple_run(
					day_code=DAY_CODE,
					HST_FILE=str(observation_file),
					SIMU_DATA_DIR=str(SIMULATION_DIR),
					ROI_FILE=str(roi_file),
					base_output=str(scale_output),
					start=START,
					stop=STOP,
					step=step,
					remark=f"step{step}",
					save_fit_h5=False,
				)

			plot.process_base_dir(str(scale_output))

		make_montage(
			roi_dir=roi_output,
			steps=(1, 2, 4, 8),
			output_name="wrl_scale_by_step_montage.png",
			tile_width=1200,
			tile_height=930,
		)


if __name__ == "__main__":
	main()
