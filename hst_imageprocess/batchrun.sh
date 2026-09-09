#!/usr/bin/env bash

set -uo pipefail

python run_day6444_lambda2_logr_sweep.py
python run_day7865_lambda2_logr_sweep.py
python run_day8377_lambda2_logr_sweep.py
python run_day13129_lambda2_logr_sweep.py

echo "All jobs completed successfully."
cleanup
