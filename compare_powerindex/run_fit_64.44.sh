#!/bin/bash

set -e

KAPPA_SMALL=-1.5
KAPPA_LARGE=-2.7
TRANSITION_RADIUS=3

STEPS=(1 2 4 8)


# ---------------------------
# day_64.44
# ---------------------------
DAY_CODE="day_64.44"
START=380
STOPS=(480 490 500)

for STOP in "${STOPS[@]}"; do
  for STEP in "${STEPS[@]}"; do
    python fit_powerlaw_constrained.py \
      --day-code "$DAY_CODE" \
      --start "$START" \
      --stop "$STOP" \
      --step "$STEP" \
      --kappa-small "$KAPPA_SMALL" \
      --kappa-large "$KAPPA_LARGE" \
      --transition-radius-mm "$TRANSITION_RADIUS"
  done
done
