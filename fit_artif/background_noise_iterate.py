import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))

import matplotlib
import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, label

SCRIPT_DIR = Path(__file__).resolve().parent
EJANAL_DIR = SCRIPT_DIR.parent
if str(EJANAL_DIR) not in sys.path:
	sys.path.insert(0, str(EJANAL_DIR))

from coordinates import day_hstfile_mapping

DEFAULT_DAY_CODE = "day_64.44"
DEFAULT_OUTPUT_DIR ="/Users/linfel/didymos/test_tail_extraction/background_noise_compare_1"
HST_ROOT = "/Users/linfel/didymos/hst_raw_JianyangLi/"


def load_hst_data(hst_path):
	with fits.open(hst_path) as hdul:
		data = np.asarray(hdul[0].data, dtype=float)
		header = hdul[0].header.copy()
	return data, header


def check_hst_data(data, header):
	blank_value = header.get("BLANK")
	checks = {
		"shape": data.shape,
		"total_pixels": int(data.size),
		"finite_pixels": int(np.isfinite(data).sum()),
		"nan_pixels": int(np.isnan(data).sum()),
		"posinf_pixels": int(np.isposinf(data).sum()),
		"neginf_pixels": int(np.isneginf(data).sum()),
		"negative_pixels": int((np.isfinite(data) & (data < 0)).sum()),
		"zero_pixels": int((np.isfinite(data) & (data == 0)).sum()),
		"blank_header_value": blank_value,
		"blank_value_pixels": int((data == blank_value).sum()) if blank_value is not None else 0,
	}
	return checks


def method1_learn_background_noise(hst_path, data, clip_sigma, max_iterations=5, convergence_tol=0.0):
	"""
	Method 1: iteratively estimate background level and background pixels using
	median/MAD clipping on the whole finite image.
	"""
	finite = np.isfinite(data)
	if not finite.any():
		raise ValueError(f"No finite pixels found in reference HST image: {hst_path}")
	if max_iterations < 1:
		raise ValueError("max_iterations must be at least 1")

	background_mask = finite.copy()
	previous_level = None
	iteration_history = []
	for iteration in range(1, max_iterations + 1):
		background_pixels = data[background_mask]
		background_level = float(np.median(background_pixels))
		mad = float(np.median(np.abs(background_pixels - background_level)))
		robust_sigma = float(1.4826 * mad)
		if robust_sigma == 0.0:
			next_background_mask = finite.copy()
		else:
			next_background_mask = finite & (np.abs(data - background_level) <= clip_sigma * robust_sigma)

		level_delta = np.nan if previous_level is None else abs(background_level - previous_level)
		iteration_history.append({
			"iteration": iteration,
			"input_background_pixels": int(background_mask.sum()),
			"output_background_pixels": int(next_background_mask.sum()),
			"background_level": background_level,
			"mad": mad,
			"robust_sigma": robust_sigma,
			"background_level_delta": float(level_delta),
		})

		background_mask = next_background_mask
		if previous_level is not None and level_delta <= convergence_tol:
			break
		previous_level = background_level

	final_background_pixels = data[background_mask]
	if final_background_pixels.size == 0:
		raise ValueError(f"Unable to determine final background mask for {hst_path}")
	background_level = float(np.median(final_background_pixels))
	mad = float(np.median(np.abs(final_background_pixels - background_level)))
	robust_sigma = float(1.4826 * mad)
	noise_samples = data[background_mask] - background_level
	noise_samples = noise_samples[np.isfinite(noise_samples)]
	if noise_samples.size == 0:
		raise ValueError(f"Unable to extract background-noise samples from {hst_path}")

	signal_threshold = background_level + clip_sigma * robust_sigma
	signal_mask = finite & (data > signal_threshold)

	return {
		"method": "method1_iterative_robust_median_mad",
		"iterations": len(iteration_history),
		"background_region_pixels": int(background_mask.sum()),
		"background_level": background_level,
		"mad": mad,
		"robust_sigma_1p4826_mad": robust_sigma,
		"signal_threshold": float(signal_threshold),
		"signal_pixels": int(signal_mask.sum()),
		"noise_mean": float(np.mean(noise_samples)),
		"noise_std": float(np.std(noise_samples)),
		"mask": background_mask,
		"signal_mask": signal_mask,
		"noise_samples": noise_samples,
		"iteration_history": iteration_history,
	}


def method2_direct_mean_std(data):
	"""Method 2: direct mean, median, and standard deviation in the whole finite image."""
	background_pixels = data[np.isfinite(data)]
	if background_pixels.size == 0:
		raise ValueError("No finite pixels found in HST image.")

	background_mean = float(np.mean(background_pixels))
	background_median = float(np.median(background_pixels))
	background_level = background_median
	noise_samples = background_pixels - background_level
	return {
		"method": "method2_direct_whole_finite_stats",
		"background_region_pixels": int(background_pixels.size),
		"background_level": background_level,
		"background_mean": background_mean,
		"background_median": background_median,
		"noise_mean": float(np.mean(noise_samples)),
		"noise_std": float(np.std(noise_samples)),
		"sample_min": float(np.min(background_pixels)),
		"sample_max": float(np.max(background_pixels)),
		"noise_samples": noise_samples,
	}


def all_finite_stats(data):
	finite = data[np.isfinite(data)]
	return {
		"method": "all_finite_pixels_direct",
		"background_region_pixels": int(finite.size),
		"background_level": float(np.mean(finite)),
		"median": float(np.median(finite)),
		"noise_std": float(np.std(finite)),
		"sample_min": float(np.min(finite)),
		"sample_max": float(np.max(finite)),
	}


def find_nucleus(signal_mask, central_fraction=0.5):
	"""Locate the dense comet nucleus while excluding image-edge artifacts."""
	if signal_mask.ndim != 2 or not signal_mask.any():
		raise ValueError("signal_mask must be a non-empty 2D Boolean array")
	if not 0.0 < central_fraction <= 1.0:
		raise ValueError("central_fraction must be in (0, 1]")
	ny, nx = signal_mask.shape
	half_y = max(1, int(round(0.5 * central_fraction * ny)))
	half_x = max(1, int(round(0.5 * central_fraction * nx)))
	center_y = ny // 2
	center_x = nx // 2
	y0, y1 = max(0, center_y - half_y), min(ny, center_y + half_y + 1)
	x0, x1 = max(0, center_x - half_x), min(nx, center_x + half_x + 1)

	# The nucleus is the thickest signal feature near the tracked image center.
	# A distance transform is insensitive to isolated bright pixels and thin trails.
	distance = distance_transform_edt(signal_mask)
	central_distance = distance[y0:y1, x0:x1]
	local_y, local_x = np.unravel_index(np.argmax(central_distance), central_distance.shape)
	nucleus_y = int(y0 + local_y)
	nucleus_x = int(x0 + local_x)
	if distance[nucleus_y, nucleus_x] <= 0.0:
		raise ValueError("No signal pixels found in the central nucleus-search region")
	return nucleus_y, nucleus_x, float(distance[nucleus_y, nucleus_x])


def extract_cometary_tail_mask(signal_mask, central_fraction=0.5, closing_iterations=1,
								dilation_iterations=1):
	"""Extract the center-seeded, elongated comet component from a signal mask."""
	signal_mask = np.asarray(signal_mask, dtype=bool)
	if closing_iterations < 0 or dilation_iterations < 0:
		raise ValueError("Tail morphology iteration counts must be non-negative")
	ny, nx = signal_mask.shape
	nucleus_y, nucleus_x, nucleus_core_radius = find_nucleus(signal_mask, central_fraction)
	nucleus_radius = max(2.0, 2.0 * nucleus_core_radius)

	y_idx, x_idx = np.indices(signal_mask.shape)
	dy = y_idx - nucleus_y
	dx = x_idx - nucleus_x
	radius = np.hypot(dy, dx)
	nucleus_seed = radius <= nucleus_radius

	structure = np.ones((3, 3), dtype=bool)
	if closing_iterations > 0:
		bridged = binary_closing(
			signal_mask,
			structure=structure,
			iterations=int(closing_iterations),
		)
	else:
		bridged = signal_mask.copy()
	labels, component_count = label(bridged, structure=structure)
	seed_labels, seed_counts = np.unique(labels[nucleus_seed & (labels > 0)], return_counts=True)
	if seed_labels.size == 0:
		raise ValueError("No connected signal component intersects the nucleus seed")
	component_label = int(seed_labels[np.argmax(seed_counts)])
	component = labels == component_label
	support = component & signal_mask

	coords = np.column_stack(np.nonzero(support & (radius > 1.5 * nucleus_radius)))
	if coords.shape[0] < 3:
		raise ValueError("Too few non-nucleus pixels to estimate the tail direction")
	offsets = coords - np.array([nucleus_y, nucleus_x])
	covariance = np.cov(offsets, rowvar=False)
	eigenvalues, eigenvectors = np.linalg.eigh(covariance)
	axis_y, axis_x = eigenvectors[:, np.argmax(eigenvalues)]

	projection = offsets[:, 0] * axis_y + offsets[:, 1] * axis_x
	positive_extent = float(np.percentile(projection[projection > 0], 99.5)) if np.any(projection > 0) else 0.0
	negative_extent = float(-np.percentile(projection[projection < 0], 0.5)) if np.any(projection < 0) else 0.0
	if negative_extent > positive_extent:
		axis_y = -axis_y
		axis_x = -axis_x

	along = dy * axis_y + dx * axis_x
	perpendicular = -dy * axis_x + dx * axis_y
	component_along = along[support]
	component_perpendicular = np.abs(perpendicular[support])
	far_tail = component_along > 3.0 * nucleus_radius
	if not np.any(far_tail):
		raise ValueError("The nucleus component has no sufficiently long one-sided tail")

	width_sample = component_perpendicular[far_tail]
	tail_half_width = float(np.percentile(width_sample, 99.0))
	tail_half_width = float(np.clip(tail_half_width, 6.0, 0.06 * min(ny, nx)))

	# Search beyond the nucleus-connected segment for collinear tail fragments.
	# This recovers a tail split by a few sub-threshold pixels without admitting
	# disconnected image-edge artifacts outside the directional corridor.
	reaches = []
	if axis_x > 0:
		reaches.append((nx - 1 - nucleus_x) / axis_x)
	elif axis_x < 0:
		reaches.append((0 - nucleus_x) / axis_x)
	if axis_y > 0:
		reaches.append((ny - 1 - nucleus_y) / axis_y)
	elif axis_y < 0:
		reaches.append((0 - nucleus_y) / axis_y)
	maximum_reach = float(min(value for value in reaches if value > 0))
	width_fraction = np.clip(along / max(maximum_reach, 1.0), 0.0, 1.0)
	local_half_width = max(6.0, 0.45 * tail_half_width) + 0.55 * tail_half_width * width_fraction
	search_corridor = (
		(along >= -nucleus_radius)
		& (along <= maximum_reach)
		& (np.abs(perpendicular) <= local_half_width)
	)

	bin_size = max(8.0, 0.5 * nucleus_radius)
	bin_edges = np.arange(0.0, maximum_reach + bin_size, bin_size)
	global_density = float(signal_mask.sum() / signal_mask.size)
	minimum_density = max(0.02, 2.0 * global_density) # reduce this to increase tail length
	active_bins = []
	for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
		bin_region = search_corridor & (along >= lo) & (along < hi)
		active_bins.append(
			bool(bin_region.any())
			and float(signal_mask[bin_region].mean()) >= minimum_density
		)

	last_active = 0
	consecutive_gaps = 0
	seen_tail = False
	for index, active in enumerate(active_bins):
		if active:
			seen_tail = True
			last_active = index
			consecutive_gaps = 0
		elif seen_tail:
			consecutive_gaps += 1
			if consecutive_gaps >= 4:
				break
	tail_length = float(min(maximum_reach, bin_edges[min(last_active + 1, len(bin_edges) - 1)]))
	corridor = search_corridor & (along <= tail_length + 2.0)

	candidate = signal_mask & corridor
	candidate_labels, candidate_count = label(candidate, structure=structure)
	tail_mask = np.zeros(signal_mask.shape, dtype=bool)
	minimum_span = max(1.0, 0.01 * nucleus_radius) # reduce this to include more small signal islands
	for candidate_label in range(1, candidate_count + 1):
		candidate_component = candidate_labels == candidate_label
		component_pixels = int(candidate_component.sum())
		if component_pixels == 0:
			continue
		component_projection = along[candidate_component]
		projection_span = float(component_projection.max() - component_projection.min())
		touches_seed = bool(np.any(candidate_component & nucleus_seed))
		if touches_seed or (component_pixels >= 2 and projection_span >= minimum_span): # the distance between
	                                                       # the island’s most upstream and downstream pixels,
	                                                       # measured parallel to the tail axis, meets the threshold.
			tail_mask |= candidate_component
	if dilation_iterations > 0:
		tail_mask = binary_dilation(
			tail_mask,
			structure=structure,
			iterations=int(dilation_iterations),
		) & corridor
	tail_mask |= nucleus_seed & signal_mask
	tail_mask_no_nucleus = tail_mask & ~nucleus_seed

	metadata = {
		"nucleus_y": nucleus_y,
		"nucleus_x": nucleus_x,
		"nucleus_core_radius_px": nucleus_core_radius,
		"nucleus_radius_px": nucleus_radius,
		"tail_angle_deg": float(np.degrees(np.arctan2(axis_y, axis_x))),
		"tail_length_px": tail_length,
		"tail_half_width_px": tail_half_width,
		"tail_bin_size_px": bin_size,
		"connected_components": int(component_count),
		"corridor_components": int(candidate_count),
		"minimum_radial_bin_density": minimum_density,
		"signal_pixels": int(signal_mask.sum()),
		"tail_mask_pixels": int(tail_mask.sum()),
		"tail_mask_no_nucleus_pixels": int(tail_mask_no_nucleus.sum()),
	}
	return tail_mask, tail_mask_no_nucleus, nucleus_seed, corridor, metadata


def remove_overlapping_artifacts(
	data,
	signal_mask,
	tail_mask,
	nucleus_seed,
	corridor,
	metadata,
	background_sigma,
	seed_sigma=5.0,
	wing_sigma=2.5,
	minimum_samples=20,
	bin_window=1,
):
	"""Remove compact positive intensity outliers from the tail corridor."""
	data = np.asarray(data, dtype=float)
	signal_mask = np.asarray(signal_mask, dtype=bool)
	tail_mask = np.asarray(tail_mask, dtype=bool)
	nucleus_seed = np.asarray(nucleus_seed, dtype=bool)
	corridor = np.asarray(corridor, dtype=bool)
	if any(mask.shape != data.shape for mask in (signal_mask, tail_mask, nucleus_seed, corridor)):
		raise ValueError("Data and artifact-cleaning masks must have matching shapes")
	if background_sigma <= 0.0:
		raise ValueError("background_sigma must be positive")
	if not 0.0 < wing_sigma < seed_sigma:
		raise ValueError("Artifact thresholds must satisfy 0 < wing_sigma < seed_sigma")
	if minimum_samples < 1 or bin_window < 0:
		raise ValueError("minimum_samples must be positive and bin_window must be non-negative")

	angle = np.radians(float(metadata["tail_angle_deg"]))
	axis_y, axis_x = np.sin(angle), np.cos(angle)
	y_idx, x_idx = np.indices(data.shape)
	dy = y_idx - float(metadata["nucleus_y"])
	dx = x_idx - float(metadata["nucleus_x"])
	along = dy * axis_y + dx * axis_x
	perpendicular = -dy * axis_x + dx * axis_y
	tail_length = float(metadata["tail_length_px"])
	bin_size = float(metadata.get("tail_bin_size_px", max(8.0, 0.5 * metadata["nucleus_radius_px"])))
	n_bins = max(1, int(np.ceil(tail_length / bin_size)))
	eligible = (
		signal_mask
		& corridor
		& ~nucleus_seed
		& np.isfinite(data)
		& (along >= 0.0)
		& (along < tail_length + 2.0)
	)

	significance = np.full(data.shape, np.nan, dtype=float)
	evaluated_bins = 0
	for index in range(n_bins):
		lo = index * bin_size
		hi = min((index + 1) * bin_size, tail_length + 2.0)
		target = eligible & (along >= lo) & (along < hi)
		if not target.any():
			continue

		stats_lo = max(0.0, (index - bin_window) * bin_size)
		stats_hi = min(tail_length + 2.0, (index + bin_window + 1) * bin_size)
		stats_region = eligible & (along >= stats_lo) & (along < stats_hi)
		values = data[stats_region]
		if values.size < minimum_samples:
			continue

		local_median = float(np.median(values))
		local_mad = float(np.median(np.abs(values - local_median)))
		effective_sigma = max(float(background_sigma), 1.4826 * local_mad)
		significance[target] = (data[target] - local_median) / effective_sigma
		evaluated_bins += 1

	seed_mask = eligible & (significance >= seed_sigma)
	wing_mask = eligible & (significance >= wing_sigma)
	wing_labels, wing_count = label(wing_mask, structure=np.ones((3, 3), dtype=bool))
	artifact_mask = np.zeros(data.shape, dtype=bool)
	rejected_tail_like_components = 0
	accepted_components = 0
	for component_label in range(1, wing_count + 1):
		component = wing_labels == component_label
		if not np.any(component & seed_mask):
			continue
		along_values = along[component]
		perpendicular_values = perpendicular[component]
		along_span = float(np.ptp(along_values)) if along_values.size > 1 else 0.0
		perpendicular_span = float(np.ptp(perpendicular_values)) if perpendicular_values.size > 1 else 0.0
		tail_like = (
			along_span > 3.0 * bin_size
			and along_span > 2.0 * max(perpendicular_span, 1.0)
		)
		if tail_like:
			rejected_tail_like_components += 1
			continue
		artifact_mask |= component
		accepted_components += 1

	clean_signal_mask = signal_mask & ~artifact_mask
	clean_tail_mask = tail_mask & ~artifact_mask
	clean_tail_mask_no_nucleus = clean_tail_mask & ~nucleus_seed
	metadata.update({
		"artifact_seed_sigma": float(seed_sigma),
		"artifact_wing_sigma": float(wing_sigma),
		"artifact_minimum_samples": int(minimum_samples),
		"artifact_bin_window": int(bin_window),
		"artifact_bins_evaluated": int(evaluated_bins),
		"artifact_seed_pixels": int(seed_mask.sum()),
		"artifact_components": int(accepted_components),
		"artifact_tail_like_components_rejected": int(rejected_tail_like_components),
		"artifact_pixels_removed": int(artifact_mask.sum()),
		"clean_signal_pixels": int(clean_signal_mask.sum()),
		"tail_mask_pixels": int(clean_tail_mask.sum()),
		"tail_mask_no_nucleus_pixels": int(clean_tail_mask_no_nucleus.sum()),
	})
	return clean_signal_mask, clean_tail_mask, clean_tail_mask_no_nucleus, artifact_mask, significance


def plot_histogram(methods, output_path, title="Background Noise Distribution"):
	import matplotlib.pyplot as plt

	styles = [
		{"color": "tab:blue", "alpha": 0.60, "sigma_linestyle": "--"},
		{"color": "tab:orange", "alpha": 0.35, "sigma_linestyle": ":"},
		{"color": "tab:green", "alpha": 0.35, "sigma_linestyle": "-."},
	]
	fig, ax = plt.subplots(figsize=(9, 6))
	ax.axvline(0.0, color="black", linewidth=1.2, label="zero after background subtraction")
	for index, method in enumerate(methods):
		style = styles[index % len(styles)]
		label = method.get("label", method["method"])
		ax.hist(
			method["noise_samples"],
			bins=180,
			alpha=style["alpha"],
			density=True,
			color=style["color"],
			label=f"{label} noise samples",
		)
		sigma = method.get("robust_sigma_1p4826_mad", method.get("noise_std"))
		if sigma is not None:
			ax.axvline(
				sigma,
				color=style["color"],
				linestyle=style["sigma_linestyle"],
				linewidth=1.4,
				label=f"{label} sigma",
			)
			ax.axvline(-sigma, color=style["color"], linestyle=style["sigma_linestyle"], linewidth=1.4)

	ax.set_yscale("log")
	ax.set_xlabel("Background-subtracted pixel value")
	ax.set_ylabel("Probability density")
	ax.set_title(title)
	ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
	ax.legend(fontsize=9)
	fig.tight_layout()
	fig.savefig(output_path, dpi=180, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)
	return output_path


def plot_image_diagnostics(data, day_code, method1_mask, signal_mask, output_dir):
	import matplotlib.pyplot as plt

	finite = np.isfinite(data)
	positive = finite & (data > 0.0)
	log_data = np.full(data.shape, np.nan, dtype=float)
	log_data[positive] = np.log10(data[positive])

	plots = [
		(
			"original_hst_log10_finite_positive.png",
			log_data,
			f"{day_code} Original HST data, log10(finite positive pixels)",
			"cividis",
			None,
			None,
		),
		(
			"method1_clipped_background_mask.png",
			method1_mask.astype(float),
			f"{day_code} Method 1 final background pixels",
			"gray",
			0.0,
			1.0,
		),
		(
			"method1_signal_mask.png",
			signal_mask.astype(float),
			f"{day_code} Method 1 signal pixels",
			"gray",
			0.0,
			1.0,
		),
		(
			"nan_pixels.png",
			np.isnan(data).astype(float),
			f"{day_code} NaN pixels",
			"gray",
			0.0,
			1.0,
		),
		(
			"negative_pixels.png",
			(finite & (data < 0.0)).astype(float),
			f"{day_code} Negative finite pixels",
			"gray",
			0.0,
			1.0,
		),
	]

	output_paths = {}
	for filename, image, title, cmap, vmin, vmax in plots:
		path = output_dir / filename
		fig, ax = plt.subplots(figsize=(8, 8))
		im = ax.imshow(image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
		ax.set_title(title)
		ax.set_xlabel("x pixel")
		ax.set_ylabel("y pixel")
		fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
		fig.tight_layout()
		fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.1)
		plt.close(fig)
		output_paths[filename] = path
	return output_paths


def get_overlay_limits(corridor, metadata):
	"""Return image-clipped plot limits containing the nucleus and tail corridor."""
	corridor_y, corridor_x = np.nonzero(corridor)
	if corridor_x.size == 0:
		raise ValueError("Cannot focus overlay plot on an empty tail corridor")

	ny, nx = corridor.shape
	nucleus_x = float(metadata["nucleus_x"])
	nucleus_y = float(metadata["nucleus_y"])
	x_min = min(float(corridor_x.min()), nucleus_x)
	x_max = max(float(corridor_x.max()), nucleus_x)
	y_min = min(float(corridor_y.min()), nucleus_y)
	y_max = max(float(corridor_y.max()), nucleus_y)
	maximum_span = max(x_max - x_min, y_max - y_min, 1.0)
	padding = max(
		20.0,
		float(metadata["nucleus_radius_px"]),
		0.05 * maximum_span,
	)

	x_limits = (
		max(-0.5, x_min - padding),
		min(nx - 0.5, x_max + padding),
	)
	y_limits = (
		max(-0.5, y_min - padding),
		min(ny - 0.5, y_max + padding),
	)
	return x_limits, y_limits


def collapse_tail_mask_to_profile(data, tail_mask, metadata, bin_width=1.0):
	"""Average tail-mask intensities across perpendicular slices of the tail axis."""
	data = np.asarray(data, dtype=float)
	tail_mask = np.asarray(tail_mask, dtype=bool)
	if data.ndim != 2 or tail_mask.shape != data.shape:
		raise ValueError("data and tail_mask must be matching 2D arrays")
	if bin_width <= 0.0:
		raise ValueError("bin_width must be > 0.0")

	angle = np.radians(float(metadata["tail_angle_deg"]))
	axis_y, axis_x = np.sin(angle), np.cos(angle)
	y_idx, x_idx = np.indices(data.shape)
	along = (
		(y_idx - float(metadata["nucleus_y"])) * axis_y
		+ (x_idx - float(metadata["nucleus_x"])) * axis_x
	)
	tail_length = float(metadata["tail_length_px"])
	n_bins = max(1, int(np.ceil(tail_length / bin_width)))
	valid = tail_mask & np.isfinite(data) & (along >= 0.0) & (along < n_bins * bin_width)
	bin_index = np.floor(along[valid] / bin_width).astype(int)

	counts = np.bincount(bin_index, minlength=n_bins)
	intensity_sums = np.bincount(bin_index, weights=data[valid], minlength=n_bins)
	mean_intensity = np.full(n_bins, np.nan, dtype=float)
	np.divide(intensity_sums, counts, out=mean_intensity, where=counts > 0)

	bin_start = np.arange(n_bins, dtype=float) * bin_width
	bin_end = bin_start + bin_width
	length_center = bin_start + 0.5 * bin_width
	log_length = np.log10(length_center)
	log_intensity = np.full(n_bins, np.nan, dtype=float)
	positive = mean_intensity > 0.0
	log_intensity[positive] = np.log10(mean_intensity[positive])
	return pd.DataFrame({
		"length_bin_start_px": bin_start,
		"length_bin_end_px": bin_end,
		"length_center_px": length_center,
		"pixel_count": counts,
		"mean_intensity": mean_intensity,
		"log10_length_px": log_length,
		"log10_mean_intensity": log_intensity,
	})


def save_tail_intensity_profile(
	data,
	tail_mask,
	metadata,
	background_level,
	noise_std,
	day_code,
	output_dir,
	log_x=False,
):
	"""Save the perpendicular-mean tail profile and its log-y diagnostic plot."""
	import matplotlib.pyplot as plt

	profile = collapse_tail_mask_to_profile(data, tail_mask, metadata)
	background_level = float(background_level)
	noise_std = float(noise_std)
	nucleus_radius = float(metadata["nucleus_radius_px"])
	profile["background_level"] = background_level
	profile["noise_std"] = noise_std
	profile["nucleus_radius_px"] = nucleus_radius
	profile_csv = output_dir / "method1_tail_intensity_profile.csv"
	xscale_name = "logx" if log_x else "linearx"
	profile_plot = output_dir / f"method1_tail_intensity_profile_{xscale_name}_logy.png"
	profile.to_csv(profile_csv, index=False)

	plotted = np.isfinite(profile["log10_mean_intensity"].to_numpy())
	if not plotted.any():
		raise ValueError("The extracted tail profile has no positive mean intensities")

	upper_noise = background_level + noise_std
	if upper_noise <= 0.0:
		raise ValueError("background_level + noise_std must be positive for a log10 plot")
	positive_anchor = background_level if background_level > 0.0 else upper_noise
	plotting_floor = max(np.finfo(float).tiny, 0.1 * positive_anchor)
	lower_noise = max(background_level - noise_std, plotting_floor)
	background_plot = max(background_level, plotting_floor)

	fig, ax = plt.subplots(figsize=(9, 5.5))
	ax.plot(
		profile["length_center_px"],
		profile["mean_intensity"],
		color="#2166ac",
		linewidth=1.5,
		marker="o",
		markersize=3.0,
		markeredgewidth=0.0,
		markevery=max(1, len(profile) // 100),
		label="Perpendicular mean intensity",
		zorder=3,
	)
	if log_x:
		ax.set_xscale("log")
	ax.set_yscale("log")
	ax.axhspan(
		lower_noise,
		upper_noise,
		color="#7f8c8d",
		alpha=0.18,
		label=r"Background Noise $\pm 1\sigma$",
		zorder=0,
	)
	for boundary in (lower_noise, upper_noise):
		ax.axhline(
			boundary,
			color="#7f8c8d",
			linewidth=0.8,
			linestyle=":",
			alpha=0.8,
			zorder=1,
		)
	ax.axhline(
		background_plot,
		color="#d95f02",
		linewidth=1.3,
		linestyle="--",
		label="Background level",
		zorder=2,
	)
	ax.axvline(
		nucleus_radius,
		color="#7b3294",
		linewidth=1.4,
		linestyle="-.",
		label=f"Nucleus radius ({nucleus_radius:.1f} px)",
		zorder=2,
	)
	ax.set_xlabel("Tail Length from Nucleus [Pixels]")
	ax.set_ylabel(r"Brightness [$W\,m^{-2}\,\mu m^{-1}\,sr^{-1}$]")
	ax.set_title(f"{day_code} Tail intensity profile")
	ax.grid(True, which="major", color="0.85", linewidth=0.7, alpha=0.8)
	ax.legend(frameon=True, framealpha=0.92, fontsize=9)
	fig.tight_layout()
	fig.savefig(profile_plot, dpi=300, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)
	return {
		"tail_intensity_profile_csv": profile_csv,
		"tail_intensity_profile_plot": profile_plot,
	}


def save_tail_mask_products(
	data,
	signal_mask,
	tail_mask,
	tail_mask_no_nucleus,
	artifact_mask,
	artifact_significance,
	nucleus_seed,
	corridor,
	metadata,
	day_code,
	output_dir,
):
	"""Save Boolean masks, extraction metadata, and final-mask diagnostics."""
	import matplotlib.pyplot as plt

	if np.any(tail_mask & artifact_mask) or np.any(tail_mask_no_nucleus & artifact_mask):
		raise ValueError("Artifact pixels must be removed from both final tail masks")
	if not np.array_equal(tail_mask_no_nucleus, tail_mask & ~nucleus_seed):
		raise ValueError("Nucleus-removed tail mask is inconsistent with the final tail mask")

	mask_path = output_dir / "method1_tail_mask.npy"
	mask_no_nucleus_path = output_dir / "method1_tail_mask_nucleus_removed.npy"
	metadata_path = output_dir / "method1_tail_mask_metadata.json"
	np.save(mask_path, tail_mask)
	np.save(mask_no_nucleus_path, tail_mask_no_nucleus)
	with open(metadata_path, "w", encoding="utf-8") as handle:
		json.dump(metadata, handle, indent=2)

	finite = np.isfinite(data)
	positive = finite & (data > 0.0)
	log_data = np.full(data.shape, np.nan, dtype=float)
	log_data[positive] = np.log10(data[positive])
	finite_log = log_data[np.isfinite(log_data)]
	vmin = float(np.percentile(finite_log, 5.0))
	vmax = float(np.percentile(finite_log, 99.9))
	x_limits, y_limits = get_overlay_limits(corridor, metadata)

	final_mask_plot = output_dir / "method1_tail_mask.png"
	fig, ax = plt.subplots(figsize=(8, 8))
	ax.imshow(tail_mask.astype(float), origin="lower", cmap="gray", vmin=0.0, vmax=1.0)
	ax.set_title(f"{day_code} Extracted cometary tail mask")
	ax.set_xlabel("x pixel")
	ax.set_ylabel("y pixel")
	fig.tight_layout()
	fig.savefig(final_mask_plot, dpi=240, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)

	artifact_mask_plot = output_dir / "method1_overlapping_artifact_mask.png"
	fig, ax = plt.subplots(figsize=(8, 8))
	ax.imshow(artifact_mask.astype(float), origin="lower", cmap="magma", vmin=0.0, vmax=1.0)
	ax.set_xlim(*x_limits)
	ax.set_ylim(*y_limits)
	ax.set_title(f"{day_code} Overlapping artifacts removed from tail")
	ax.set_xlabel("x pixel")
	ax.set_ylabel("y pixel")
	fig.tight_layout()
	fig.savefig(artifact_mask_plot, dpi=240, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)

	artifact_significance_plot = output_dir / "method1_overlapping_artifact_significance.png"
	significance_limit = float(metadata["artifact_seed_sigma"])
	fig, ax = plt.subplots(figsize=(8, 8))
	im = ax.imshow(
		np.ma.masked_invalid(artifact_significance),
		origin="lower",
		cmap="coolwarm",
		vmin=-significance_limit,
		vmax=significance_limit,
	)
	if artifact_mask.any():
		ax.contour(artifact_mask.astype(float), levels=[0.5], colors="#ff00ff", linewidths=0.7)
	ax.set_xlim(*x_limits)
	ax.set_ylim(*y_limits)
	ax.set_title(f"{day_code} Local tail-bin residual significance")
	ax.set_xlabel("x pixel")
	ax.set_ylabel("y pixel")
	fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Local residual significance")
	fig.tight_layout()
	fig.savefig(artifact_significance_plot, dpi=240, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)

	overlay_plot = output_dir / "method1_tail_mask_overlay.png"
	focus_width = x_limits[1] - x_limits[0]
	focus_height = y_limits[1] - y_limits[0]
	overlay_height = float(np.clip(10.0 * focus_height / max(focus_width, 1.0), 3.5, 8.0))
	fig, ax = plt.subplots(figsize=(10, overlay_height))
	ax.imshow(log_data, origin="lower", cmap="cividis", vmin=vmin, vmax=vmax)
	ax.contour(signal_mask.astype(float), levels=[0.5], colors="white", linewidths=0.25, alpha=0.25)
	ax.contour(corridor.astype(float), levels=[0.5], colors="cyan", linewidths=0.5, alpha=0.7)
	ax.contour(tail_mask.astype(float), levels=[0.5], colors="red", linewidths=0.5, alpha=0.5)
	if artifact_mask.any():
		ax.contour(artifact_mask.astype(float), levels=[0.5], colors="#ff00ff", linewidths=0.6, alpha=0.8)
	ax.scatter(
		[metadata["nucleus_x"]],
		[metadata["nucleus_y"]],
		marker="+",
		s=70,
		color="cyan",
		linewidths=1.0,
	)
	axis_length = metadata["tail_length_px"]
	angle = np.radians(metadata["tail_angle_deg"])
	ax.plot(
		[metadata["nucleus_x"], metadata["nucleus_x"] + axis_length * np.cos(angle)],
		[metadata["nucleus_y"], metadata["nucleus_y"] + axis_length * np.sin(angle)],
		color="cyan",
		linestyle="--",
		linewidth=0.7,
	)
	ax.set_xlim(*x_limits)
	ax.set_ylim(*y_limits)
	ax.set_title(
		f"{day_code} Extracted tail: angle={metadata['tail_angle_deg']:.1f} deg, "
		f"length={metadata['tail_length_px']:.0f} px"
	)
	ax.set_xlabel("x pixel")
	ax.set_ylabel("y pixel")
	fig.tight_layout()
	fig.savefig(overlay_plot, dpi=400, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)

	no_nucleus_plot = output_dir / "method1_tail_mask_nucleus_removed.png"
	fig, ax = plt.subplots(figsize=(8, 8))
	ax.imshow(tail_mask_no_nucleus.astype(float), origin="lower", cmap="gray", vmin=0.0, vmax=1.0)
	ax.contour(nucleus_seed.astype(float), levels=[0.5], colors="cyan", linewidths=0.6)
	ax.set_title(f"{day_code} Extracted cometary tail mask, nucleus removed")
	ax.set_xlabel("x pixel")
	ax.set_ylabel("y pixel")
	fig.tight_layout()
	fig.savefig(no_nucleus_plot, dpi=240, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)

	return {
		"tail_mask_npy": mask_path,
		"tail_mask_nucleus_removed_npy": mask_no_nucleus_path,
		"tail_mask_metadata": metadata_path,
		"tail_mask_plot": final_mask_plot,
		"overlapping_artifact_mask_plot": artifact_mask_plot,
		"overlapping_artifact_significance_plot": artifact_significance_plot,
		"tail_mask_overlay": overlay_plot,
		"tail_mask_nucleus_removed_plot": no_nucleus_plot,
	}


def write_report(output_dir, hst_path, checks, method1, method2, finite_stats, histogram_paths):
	rows = [
		{k: v for k, v in method1.items() if k not in {"mask", "signal_mask", "noise_samples", "iteration_history"}},
		{k: v for k, v in method2.items() if k != "noise_samples"},
		finite_stats,
	]
	summary_csv = output_dir / "background_noise_method_comparison.csv"
	pd.DataFrame(rows).to_csv(summary_csv, index=False)

	report_path = output_dir / "background_noise_method_comparison.txt"
	with open(report_path, "w", encoding="utf-8") as handle:
		handle.write(f"HST path: {hst_path}\n\n")
		handle.write("Data checks\n")
		for key, value in checks.items():
			handle.write(f"  {key}: {value}\n")
		handle.write("\nMethod 1 iteration history\n")
		handle.write(
			"  iteration  input_pixels  output_pixels  background_level  "
			"mad  robust_sigma  level_delta\n"
		)
		for row in method1["iteration_history"]:
			handle.write(
				f"  {row['iteration']:9d}  "
				f"{row['input_background_pixels']:12d}  "
				f"{row['output_background_pixels']:13d}  "
				f"{row['background_level']:.8e}  "
				f"{row['mad']:.8e}  "
				f"{row['robust_sigma']:.8e}  "
				f"{row['background_level_delta']:.8e}\n"
			)
		handle.write("\nInterpretation\n")
		handle.write(
			"Method 1 starts from all finite pixels, uses the median as the background level, "
			"then MAD = median(|x - median|), and iteratively recomputes these values after "
			"masking pixels outside clip_sigma*robust_sigma. "
			"For Gaussian noise, 1.4826*MAD estimates the standard deviation while being less sensitive "
			"to stars, comet signal, cosmic rays, and other outliers.\n"
		)
		handle.write(
			"Method 2 computes direct mean, median, and standard deviation over all finite pixels. "
			"Its background_level is the median, while background_mean is included to show sensitivity "
			"to outlier tails and non-background contamination.\n\n"
		)
		handle.write(f"Summary CSV: {summary_csv}\n")
		handle.write(f"Comparison histogram: {histogram_paths['comparison']}\n")
		handle.write(f"Method 1 histogram: {histogram_paths['method1']}\n")
	return summary_csv, report_path


def main():
	parser = argparse.ArgumentParser(description="Compare robust and direct HST background/noise estimates.")
	parser.add_argument(
		"--day-code",
		help=f"Observation day code (default: {DEFAULT_DAY_CODE} when no input option is given).",
	)
	parser.add_argument("--fits-path", help="Path to an artificial pseudo-HST FITS file.")
	parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
	parser.add_argument("--clip-sigma", type=float, default=3.0)
	parser.add_argument("--max-iterations", type=int, default=10)
	parser.add_argument("--convergence-tol", type=float, default=0.0)
	parser.add_argument("--nucleus-search-fraction", type=float, default=0.1)
	parser.add_argument("--tail-closing-iterations", type=int, default=1)
	parser.add_argument("--tail-dilation-iterations", type=int, default=0)
	parser.add_argument("--artifact-seed-sigma", type=float, default=5.0)
	parser.add_argument("--artifact-wing-sigma", type=float, default=2.5)
	parser.add_argument("--artifact-min-bin-pixels", type=int, default=20)
	parser.add_argument("--artifact-bin-window", type=int, default=1)
	args = parser.parse_args()
	matplotlib.use("Agg")

	if args.day_code is not None and args.fits_path is not None:
		parser.error("--day-code and --fits-path cannot be used together")

	day_code = args.day_code or DEFAULT_DAY_CODE
	if args.fits_path is not None:
		hst_path = str(Path(args.fits_path).expanduser().resolve())
	elif day_code not in day_hstfile_mapping:
		valid = ", ".join(sorted(day_hstfile_mapping))
		raise ValueError(f"Unknown day_code {day_code!r}. Valid options: {valid}")
	else:
		hst_path = os.path.join(HST_ROOT, day_hstfile_mapping[day_code])

	output_dir = Path(args.output_dir).expanduser().resolve()
	output_dir.mkdir(parents=True, exist_ok=True)

	data, header = load_hst_data(hst_path)
	if args.fits_path is not None:
		day_code = str(header.get("DAYCODE", "Missing DAYCODE"))
	checks = check_hst_data(data, header)
	finite_data = data[np.isfinite(data)]
	if finite_data.size == 0:
		raise ValueError(f"No finite pixels found in {hst_path}")

	method1 = method1_learn_background_noise(
		hst_path,
		data,
		args.clip_sigma,
		args.max_iterations,
		args.convergence_tol,
	)
	method2 = method2_direct_mean_std(data)
	finite_stats = all_finite_stats(data)

	method1_plot = {**method1, "label": "Method 1"}
	method2_plot = {**method2, "label": "Method 2"}
	comparison_histogram_path = plot_histogram(
		[method1_plot, method2_plot],
		output_dir / "background_noise_histogram.png",
	)
	method1_histogram_path = plot_histogram(
		[method1_plot],
		output_dir / "method1_background_noise_histogram.png",
		"Method 1 Background Noise Distribution",
	)
	histogram_paths = {
		"comparison": comparison_histogram_path,
		"method1": method1_histogram_path,
	}
	diagnostic_paths = plot_image_diagnostics(data, day_code, method1["mask"], method1["signal_mask"], output_dir)
	tail_mask, tail_mask_no_nucleus, nucleus_seed, corridor, tail_metadata = extract_cometary_tail_mask(
		method1["signal_mask"],
		central_fraction=args.nucleus_search_fraction,
		closing_iterations=args.tail_closing_iterations,
		dilation_iterations=args.tail_dilation_iterations,
	)
	clean_signal_mask, tail_mask, tail_mask_no_nucleus, artifact_mask, artifact_significance = (
		remove_overlapping_artifacts(
			data,
			method1["signal_mask"],
			tail_mask,
			nucleus_seed,
			corridor,
			tail_metadata,
			method1["robust_sigma_1p4826_mad"],
			seed_sigma=args.artifact_seed_sigma,
			wing_sigma=args.artifact_wing_sigma,
			minimum_samples=args.artifact_min_bin_pixels,
			bin_window=args.artifact_bin_window,
		)
	)
	tail_product_paths = save_tail_mask_products(
		data,
		clean_signal_mask,
		tail_mask,
		tail_mask_no_nucleus,
		artifact_mask,
		artifact_significance,
		nucleus_seed,
		corridor,
		tail_metadata,
		day_code,
		output_dir,
	)
	tail_profile_paths = save_tail_intensity_profile(
		data,
		tail_mask,
		tail_metadata,
		method1["background_level"],
		method1["noise_std"],
		day_code,
		output_dir,
	)
	summary_csv, report_path = write_report(
		output_dir,
		hst_path,
		checks,
		method1,
		method2,
		finite_stats,
		histogram_paths,
	)

	print(f"Summary CSV: {summary_csv}")
	print(f"Report: {report_path}")
	print(f"Comparison histogram: {comparison_histogram_path}")
	print(f"Method 1 histogram: {method1_histogram_path}")
	for name, path in diagnostic_paths.items():
		print(f"{name}: {path}")
	for name, path in tail_product_paths.items():
		print(f"{name}: {path}")
	for name, path in tail_profile_paths.items():
		print(f"{name}: {path}")


if __name__ == "__main__":
	main()
	"""
	python background_noise_iterate.py \
	--fits-path /Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed_4/day_64.44_370-500_step1/I_artif_scale2.fits \
	--output-dir /Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed_4/artif_scale2_bg_noise_dilate1_tailmask \
	--tail-dilation-iterations 1


	python background_noise_iterate.py \
	--day-code day_64.44 \
	--output-dir /Users/linfel/didymos/hst_noise_analysis/day_64.44_bg_noise_dilate1_tailmask_new \
	--tail-dilation-iterations 1

	"""
