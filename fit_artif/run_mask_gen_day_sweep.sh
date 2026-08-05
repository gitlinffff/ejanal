#!/bin/bash

set -euo pipefail

for day in 83.77 131.29; do
  python background_noise_iterate.py \
    --day-code "day_${day}" \
    --output-dir "/Users/linfel/didymos/hst_noise_analysis/day_${day}_bg_noise_dilate1_tailmask_new" \
    --tail-dilation-iterations 1
done
