#!/bin/bash

set -euo pipefail

FITS_PATH="/Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed_4/day_64.44_370-500_step1/I_artif_scale1.fits"
BASE_OUTPUT="/Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed_4"
NUCL_FRAC=0.03

for dilate_iter in 0 1 2; do
    dilate_label="${dilate_iter%.*}"

    python background_noise_iterate.py \
        --fits-path "$FITS_PATH" \
        --output-dir "${BASE_OUTPUT}/artif_scale1_bg_noise_dilate${dilate_label}_tailmask" \
				--tail-dilation-iterations "$dilate_iter" \
				--nucleus-search-fraction "$NUCL_FRAC"
done
