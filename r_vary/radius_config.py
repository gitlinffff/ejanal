"""Shared particle-radius configuration for the r_vary pipeline."""

import numpy as np


RADIUS_MIN_M = 1.0e-4
RADIUS_MAX_M = 1.0e-1
NUM_RADIUS_SETS = 3
PARTICLES_PER_RADIUS_SET = 100_000
BINS_PER_RADIUS_SET = 10


def radius_set_edges_m(
    radius_min_m=RADIUS_MIN_M,
    radius_max_m=RADIUS_MAX_M,
    num_radius_sets=NUM_RADIUS_SETS,
):
    """Return logarithmically spaced boundaries for the radius sets."""
    if radius_min_m <= 0.0 or radius_max_m <= radius_min_m:
        raise ValueError("Require 0 < radius_min_m < radius_max_m.")
    if num_radius_sets <= 0:
        raise ValueError("num_radius_sets must be positive.")
    return np.geomspace(radius_min_m, radius_max_m, num_radius_sets + 1)


def radius_bin_edges_m(
    radius_min_m=RADIUS_MIN_M,
    radius_max_m=RADIUS_MAX_M,
    num_radius_sets=NUM_RADIUS_SETS,
    bins_per_radius_set=BINS_PER_RADIUS_SET,
):
    """Linearly subdivide each logarithmic radius set."""
    if bins_per_radius_set <= 0:
        raise ValueError("bins_per_radius_set must be positive.")
    set_edges = radius_set_edges_m(radius_min_m, radius_max_m, num_radius_sets)
    pieces = [
        np.linspace(lower, upper, bins_per_radius_set + 1)
        for lower, upper in zip(set_edges[:-1], set_edges[1:])
    ]
    return np.concatenate([pieces[0], *(piece[1:] for piece in pieces[1:])])
