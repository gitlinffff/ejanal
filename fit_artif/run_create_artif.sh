#!/bin/bash

set -e

KAPPA_SMALL=-1.5
KAPPA_LARGE=-2.7
TRANSITION_RADIUS=33.14

STEPS=(1)


# ---------------------------
# day_64.44
# ---------------------------
DAY_CODE="day_64.44"
START=370
STOPS=( 500)

for STOP in "${STOPS[@]}"; do
  for STEP in "${STEPS[@]}"; do
    python create_artif.py \
      --day-code "$DAY_CODE" \
      --start "$START" \
      --stop "$STOP" \
      --step "$STEP" \
      --kappa-small "$KAPPA_SMALL" \
      --kappa-large "$KAPPA_LARGE" \
      --transition-radius-mm "$TRANSITION_RADIUS"
  done
done
