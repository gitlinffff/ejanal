#!/bin/bash

set -e

KAPPA_SMALL=-1.5
KAPPA_LARGE=-2.7
TRANSITION_RADIUS=3

STEPS=(1 2 4 8)


# ---------------------------
# day_5.70
# ---------------------------
DAY_CODE="day_5.70"
START=200
STOPS=(310 330 360 390)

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

# ---------------------------
# day_11.86
# ---------------------------
DAY_CODE="day_11.86"
START=260
STOPS=(380 430 480)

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

# ---------------------------
# day_14.91
# ---------------------------
DAY_CODE="day_14.91"
START=270
STOPS=(410 450 490)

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
