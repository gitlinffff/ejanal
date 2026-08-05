#!/usr/bin/env bash
# Shut down the computer after finishing jobs


set -uo pipefail

sudo -v

# Refresh sudo credentials periodically while the script runs.
while true; do
  sudo -n true
  sleep 60
done &
SUDO_KEEPALIVE_PID=$!

cleanup() {
  kill "$SUDO_KEEPALIVE_PID" 2>/dev/null || true
}
trap cleanup EXIT

python run_day7865_lambda2_logr_sweep.py
python run_day8377_lambda2_logr_sweep.py
python run_day13129_lambda2_logr_sweep.py

echo "All jobs completed successfully. Shutting down..."
cleanup
trap - EXIT
sudo shutdown -h now
