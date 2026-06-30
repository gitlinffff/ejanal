import argparse
import json
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation, gaussian_filter, label, map_coordinates

from coordinates import day_hstfile_mapping
from tail_intensity_compare import load_and_preprocess_fits


"""
Batch usage example:

  python repos/ejanal/hst_imageprocess/extract_tail_mask.py \
    --day-codes day_64.44 day_78.65 \
    --hst-root /path/to/hst_raw_JianyangLi \
    --output-root workspace/tail_mask_outputs

Direct-file usage example:

  python repos/ejanal/hst_imageprocess/extract_tail_mask.py \
    --day-codes day_64.44 \
    --fits-files workspace/stack_31_long.fits \
    --output-root workspace/tail_mask_outputs \
		--search-length-km 6000.0
	python extract_tail_mask.py \
			--day-codes day_83.77 \
			--hst-root /Users/linfel/didymos/hst_raw_JianyangLi \
			--output-root /Users/linfel/didymos/mask_test \
			--search-width-km 150 \
			--mask-threshold-offset 0.15 \
			--contrast-threshold 0.20 \
			--mask-width-km 140 \
			--seed-radius-km 40.0
"""


def parse_args():
	parser = argparse.ArgumentParser(
		description=(
			"Extract comet tail masks from one or more HST FITS files. The algorithm smooths "
			"the log10 image, finds the nucleus as the brightest smoothed pixel, scans trial "
			"tail angles, estimates a background profile from side bands, thresholds a tail "
			"corridor, and keeps the connected thresholded component attached to the nucleus seed."
		),
		formatter_class=argparse.ArgumentDefaultsHelpFormatter,
	)
	parser.add_argument(
		"--day-codes",
		nargs="+",
		required=True,
		help="One or more day codes defined in coordinates.py.",
	)
	parser.add_argument(
		"--fits-files",
		nargs="*",
		help=(
			"Optional explicit FITS file paths. Omit this to resolve paths from --hst-root and "
			"day_hstfile_mapping. If supplied, its length must be 1 for one day code or match "
			"--day-codes."
		),
	)
	parser.add_argument(
		"--hst-root",
		default=None,
		help=(
			"Root directory prepended to the mapped FITS filename in day_hstfile_mapping when "
			"--fits-files is omitted."
		),
	)
	parser.add_argument(
		"--output-root",
		required=True,
		help="Root directory. Outputs are written under <output-root>/<day-code>.",
	)
	parser.add_argument(
		"--smooth-sigma",
		type=float,
		default=1.5,
		help=(
			"Gaussian smoothing sigma in image pixels before angle search and thresholding. "
			"Larger values suppress pixel noise but can blur narrow tail structure."
		),
	)
	parser.add_argument(
		"--search-length-km",
		type=float,
		default=25000.0,
		help=(
			"Maximum distance from the nucleus, in km, used for tail-angle scoring and radial "
			"profile bins. If no active contrast bins are found, this becomes the mask length."
		),
	)
	parser.add_argument(
		"--search-width-km",
		type=float,
		default=150.0,
		help=(
			"Half-width, in km, of the cross-tail strip sampled during angle estimation. "
			"Wider strips make the angle score less sensitive to a narrow centerline."
		),
	)
	parser.add_argument(
		"--mask-width-km",
		type=float,
		default=140.0,
		help=(
			"Half-width, in km, of the final tail corridor. Pixels must fall within this "
			"cross-tail distance to be included; side background bands are sampled from "
			"2 to 4 times this width."
		),
	)
	parser.add_argument(
		"--radial-start-km",
		type=float,
		default=60.0,
		help=(
			"Inner radius, in km, where angle scoring starts. Increasing this ignores the "
			"nucleus-dominated core when choosing the tail direction."
		),
	)
	parser.add_argument(
		"--angle-samples",
		type=int,
		default=361,
		help=(
			"Number of uniformly spaced trial angles over [-pi, pi) used to choose the tail "
			"direction. Larger values give finer angular resolution at higher cost."
		),
	)
	parser.add_argument(
		"--bin-size-km",
		type=float,
		default=125.0,
		help=(
			"Radial bin size, in km, for estimating the along-tail profile and side-band "
			"background. Larger bins make the tail-length decision smoother but less local."
		),
	)
	parser.add_argument(
		"--contrast-threshold",
		type=float,
		default=0.20,
		help=(
			"Minimum smoothed log10 tail-minus-background contrast for a radial bin to count "
			"as active. The last active bin sets the outer tail length."
		),
	)
	parser.add_argument(
		"--mask-threshold-offset",
		type=float,
		default=0.15,
		help=(
			"Offset added to the interpolated side-band background profile in log10 units. "
			"Pixels inside the corridor are selected only if the smoothed image is above "
			"background plus this offset."
		),
	)
	parser.add_argument(
		"--seed-radius-km",
		type=float,
		default=40.0,
		help=(
			"Radius, in km, of the nucleus seed region. After thresholding, only connected "
			"components touching this seed are kept, and the seed itself is included in the "
			"full mask before the no-nucleus mask is derived."
		),
	)
	parser.add_argument(
		"--dilation-iterations",
		type=int,
		default=2,
		help=(
			"Number of binary dilation iterations applied to the connected tail component, "
			"clipped back to the final corridor. Larger values slightly expand/fill the mask."
		),
	)
	parser.add_argument(
		"--centerline-mode",
		choices=("straight", "curved"),
		default="straight",
		help=(
			"Tail geometry model. 'straight' uses one fixed angle from the nucleus. 'curved' "
			"traces the local brightness ridge in radial bins and builds the mask around the "
			"smoothed curved centerline."
		),
	)
	parser.add_argument(
		"--inner-angle-length-km",
		type=float,
		default=4000.0,
		help=(
			"For curved mode, estimate the initial direction using only this inner radial "
			"distance. This anchors the coordinate system near the nucleus before tracing "
			"the outer bend."
		),
	)
	parser.add_argument(
		"--trace-start-km",
		type=float,
		default=250.0,
		help="For curved mode, first radial distance where the tail ridge is traced.",
	)
	parser.add_argument(
		"--trace-stop-km",
		type=float,
		default=None,
		help=(
			"For curved mode, last radial distance where the tail ridge is traced. If omitted, "
			"--search-length-km is used."
		),
	)
	parser.add_argument(
		"--trace-bin-size-km",
		type=float,
		default=250.0,
		help=(
			"For curved mode, radial spacing between traced centerline points. Smaller values "
			"follow local curvature more closely but are noisier."
		),
	)
	parser.add_argument(
		"--trace-half-width-km",
		type=float,
		default=1000.0,
		help=(
			"For curved mode, maximum cross-tail offset searched for the local brightness peak "
			"at each radial bin."
		),
	)
	parser.add_argument(
		"--trace-offset-samples",
		type=int,
		default=81,
		help="For curved mode, number of cross-tail offsets sampled at each radial bin.",
	)
	parser.add_argument(
		"--centerline-smooth-bins",
		type=int,
		default=5,
		help=(
			"For curved mode, moving-median window in traced radial bins used to smooth the "
			"centerline offsets. Use 1 for no smoothing."
		),
	)
	parser.add_argument(
		"--centerline-min-contrast",
		type=float,
		default=0.03,
		help=(
			"For curved mode, minimum local log10 contrast between the traced ridge peak and "
			"the edge offsets. Lower values trace fainter outer tail but are more noise-prone."
		),
	)
	return parser.parse_args()


def resolve_jobs(day_codes, fits_files, hst_root):
	if fits_files:
		if len(fits_files) not in (1, len(day_codes)):
			raise ValueError("--fits-files must have length 1 or match --day-codes.")
		if len(fits_files) == 1 and len(day_codes) > 1:
			raise ValueError("A single --fits-files entry can only be used with one day code.")
		return list(zip(day_codes, fits_files))

	if not hst_root:
		raise ValueError("--hst-root is required when --fits-files is omitted.")

	jobs = []
	for day_code in day_codes:
		if day_code not in day_hstfile_mapping:
			raise KeyError(f"Unknown day_code: {day_code}")
		jobs.append((day_code, os.path.join(hst_root, day_hstfile_mapping[day_code])))
	return jobs


def load_hst_arrays(filepath, day_code):
	log10_hst, extent, pixel_km, nx, ny = load_and_preprocess_fits(filepath, day_code)
	if log10_hst is None:
		raise FileNotFoundError(filepath)

	with fits.open(filepath) as hdul:
		raw_hst = np.asarray(hdul[0].data, dtype=float)

	raw_hst[raw_hst < 0] = 0
	raw_hst[~np.isfinite(raw_hst)] = 0
	valid = raw_hst > 0
	return log10_hst, valid, extent, pixel_km, nx, ny


def estimate_tail_angle(smoothed_log, nucleus_rc, search_length_px, search_width_px, radial_start_px, angle_samples):
	cy, cx = nucleus_rc
	angles = np.linspace(-np.pi, np.pi, angle_samples, endpoint=False)
	radii = np.linspace(radial_start_px, search_length_px, 360)
	offsets = np.linspace(-search_width_px, search_width_px, 9)
	fill_value = float(np.nanmin(smoothed_log))
	best_score = -np.inf
	best_angle = 0.0

	for angle in angles:
		rows = cy + np.sin(angle) * radii[:, None] + np.cos(angle) * offsets[None, :]
		cols = cx + np.cos(angle) * radii[:, None] - np.sin(angle) * offsets[None, :]
		samples = map_coordinates(smoothed_log, [rows, cols], order=1, mode="constant", cval=fill_value)
		score = float(np.mean(np.percentile(samples, 70, axis=1)))
		if score > best_score:
			best_score = score
			best_angle = float(angle)

	return best_angle


def moving_nanmedian(values, window):
	if window <= 1:
		return values.copy()

	window = int(window)
	if window % 2 == 0:
		window += 1
	half = window // 2
	smoothed = np.full_like(values, np.nan, dtype=float)
	for i in range(values.size):
		lo = max(0, i - half)
		hi = min(values.size, i + half + 1)
		if np.any(np.isfinite(values[lo:hi])):
			smoothed[i] = np.nanmedian(values[lo:hi])
	return smoothed


def trace_curved_centerline(smoothed, nucleus_rc, angle, search_length_px, trace_start_px,
							trace_stop_px, trace_bin_size_px, trace_half_width_px,
							trace_offset_samples, centerline_smooth_bins,
							centerline_min_contrast):
	cy, cx = nucleus_rc
	trace_stop_px = min(trace_stop_px, search_length_px)
	radii = np.arange(trace_start_px, trace_stop_px + trace_bin_size_px, trace_bin_size_px)
	offsets = np.linspace(-trace_half_width_px, trace_half_width_px, trace_offset_samples)
	fill_value = float(np.nanmin(smoothed))
	raw_offsets = []
	contrasts = []

	for radius in radii:
		rows = cy + np.sin(angle) * radius + np.cos(angle) * offsets
		cols = cx + np.cos(angle) * radius - np.sin(angle) * offsets
		samples = map_coordinates(smoothed, [rows, cols], order=1, mode="constant", cval=fill_value)
		peak_idx = int(np.nanargmax(samples))
		edge_count = max(3, int(0.15 * offsets.size))
		edge_samples = np.r_[samples[:edge_count], samples[-edge_count:]]
		edge_level = float(np.nanpercentile(edge_samples, 75))
		contrast = float(samples[peak_idx] - edge_level)
		raw_offsets.append(float(offsets[peak_idx]) if contrast >= centerline_min_contrast else np.nan)
		contrasts.append(contrast)

	raw_offsets = np.asarray(raw_offsets, dtype=float)
	contrasts = np.asarray(contrasts, dtype=float)
	valid_trace = np.isfinite(raw_offsets)
	if valid_trace.sum() < 2:
		raw_offsets[:] = 0.0
		valid_trace[:] = True

	filled_offsets = np.interp(radii, radii[valid_trace], raw_offsets[valid_trace])
	smooth_offsets = moving_nanmedian(filled_offsets, centerline_smooth_bins)
	return radii, smooth_offsets, raw_offsets, contrasts


def build_tail_mask(log10_hst, valid, pixel_km, smooth_sigma, search_length_km, search_width_km,
					mask_width_km, radial_start_km, angle_samples, bin_size_km,
					contrast_threshold, mask_threshold_offset, seed_radius_km,
					dilation_iterations, centerline_mode, inner_angle_length_km,
					trace_start_km, trace_stop_km, trace_bin_size_km,
					trace_half_width_km, trace_offset_samples,
					centerline_smooth_bins, centerline_min_contrast):
	smoothed = gaussian_filter(log10_hst, smooth_sigma)
	nucleus_rc = np.unravel_index(np.nanargmax(smoothed), smoothed.shape)
	search_length_px = max(10.0, search_length_km / pixel_km)
	search_width_px = max(2.0, search_width_km / pixel_km)
	mask_width_px = max(2.0, mask_width_km / pixel_km)
	radial_start_px = max(2.0, radial_start_km / pixel_km)
	seed_radius_px = max(2.0, seed_radius_km / pixel_km)
	angle_search_length_px = search_length_px
	if centerline_mode == "curved":
		angle_search_length_px = max(radial_start_px + 10.0, inner_angle_length_km / pixel_km)
	angle = estimate_tail_angle(
		smoothed, nucleus_rc, angle_search_length_px, search_width_px, radial_start_px, angle_samples
	)

	cy, cx = nucleus_rc
	y_idx, x_idx = np.indices(log10_hst.shape)
	dx = x_idx - cx
	dy = y_idx - cy
	along = dx * np.cos(angle) + dy * np.sin(angle)
	perp = -dx * np.sin(angle) + dy * np.cos(angle)
	centerline = np.zeros_like(along)
	trace_metadata = None
	if centerline_mode == "curved":
		trace_stop_km = search_length_km if trace_stop_km is None else trace_stop_km
		trace_radii, trace_offsets, raw_offsets, trace_contrasts = trace_curved_centerline(
			smoothed=smoothed,
			nucleus_rc=nucleus_rc,
			angle=angle,
			search_length_px=search_length_px,
			trace_start_px=max(0.0, trace_start_km / pixel_km),
			trace_stop_px=max(0.0, trace_stop_km / pixel_km),
			trace_bin_size_px=max(4.0, trace_bin_size_km / pixel_km),
			trace_half_width_px=max(mask_width_px, trace_half_width_km / pixel_km),
			trace_offset_samples=trace_offset_samples,
			centerline_smooth_bins=centerline_smooth_bins,
			centerline_min_contrast=centerline_min_contrast,
		)
		centerline = np.interp(along, trace_radii, trace_offsets, left=trace_offsets[0], right=trace_offsets[-1])
		trace_metadata = {
			"trace_radii_km": [float(value * pixel_km) for value in trace_radii],
			"trace_offsets_km": [float(value * pixel_km) for value in trace_offsets],
			"raw_trace_offsets_km": [None if not np.isfinite(value) else float(value * pixel_km) for value in raw_offsets],
			"trace_contrasts": [float(value) for value in trace_contrasts],
		}
	perp_from_centerline = perp - centerline

	bin_size_px = max(4.0, bin_size_km / pixel_km)
	bin_edges = np.arange(0.0, search_length_px + bin_size_px, bin_size_px)
	profile = []
	background = []
	for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
		core = (along >= lo) & (along < hi) & (np.abs(perp_from_centerline) <= mask_width_px) & valid
		side = (
			(along >= lo) & (along < hi)
			& (np.abs(perp_from_centerline) >= 2 * mask_width_px)
			& (np.abs(perp_from_centerline) <= 4 * mask_width_px) & valid
		)
		profile.append(np.percentile(smoothed[core], 75) if np.any(core) else np.nan)
		background.append(np.percentile(smoothed[side], 75) if np.any(side) else np.nan)

	profile = np.asarray(profile)
	background = np.asarray(background)
	background_fallback = float(np.nanmedian(background)) if np.any(np.isfinite(background)) else float(np.nanmedian(smoothed[valid]))
	background = np.where(np.isfinite(background), background, background_fallback)
	contrast = np.where(np.isfinite(profile), profile - background, -np.inf)
	contrast = np.convolve(contrast, np.ones(5) / 5.0, mode="same")
	active = contrast > contrast_threshold
	active_indices = np.flatnonzero(active)
	if active_indices.size == 0:
		tail_length_px = search_length_px
	else:
		tail_length_px = float(bin_edges[min(active_indices[-1] + 1, len(bin_edges) - 1)])

	bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
	local_threshold = np.interp(
		along,
		bin_centers,
		background + mask_threshold_offset,
		left=background_fallback + mask_threshold_offset,
		right=background_fallback + mask_threshold_offset,
	)
	corridor = (along >= 0) & (along <= tail_length_px) & (np.abs(perp_from_centerline) <= mask_width_px) & valid
	binary = corridor & (smoothed >= local_threshold)
	seed = (dx * dx + dy * dy) <= seed_radius_px ** 2
	labeled, _ = label(binary)
	seed_labels = np.unique(labeled[seed & (labeled > 0)])
	tail_mask_2d = np.isin(labeled, seed_labels)
	tail_mask_2d = binary_dilation(tail_mask_2d, iterations=dilation_iterations) & corridor
	tail_mask_2d |= seed

	metadata = {
		"nucleus_rc": (int(cy), int(cx)),
		"centerline_mode": centerline_mode,
		"angle_deg": float(np.degrees(angle)),
		"tail_length_km": float(tail_length_px * pixel_km),
		"mask_width_km": float(mask_width_px * pixel_km),
		"seed_radius_km": float(seed_radius_px * pixel_km),
	}
	if trace_metadata is not None:
		metadata.update(trace_metadata)
	return tail_mask_2d.ravel(), tail_mask_2d, seed, metadata


def apply_mask(image_2d, mask_1d):
	mask_2d = mask_1d.reshape(image_2d.shape)
	masked = image_2d.copy()
	masked[~mask_2d] = np.nan
	return masked


def plot_tail_overlay(log10_hst, mask_2d, extent, output_path, day_code, metadata):
	ny, nx = log10_hst.shape
	x_edges = np.linspace(extent[0], extent[1], nx + 1)
	y_edges = np.linspace(extent[2], extent[3], ny + 1)
	X, Y = np.meshgrid(x_edges, y_edges)

	plt.figure(figsize=(8, 8))
	ax = plt.gca()
	pc = ax.pcolormesh(X, Y, log10_hst, cmap="cividis", shading="auto", vmin=-8, vmax=np.nanmax(log10_hst))
	ax.contour(X[:-1, :-1], Y[:-1, :-1], mask_2d.astype(float), levels=[0.5], colors="red", linewidths=0.8)
	plt.colorbar(pc, orientation="horizontal", pad=0.1, shrink=0.8, aspect=30, label=r"$\log_{10}$(Pixel Value)")
	ax.set_aspect("equal", adjustable="box")
	ax.set_xlabel("X Distance (km)")
	ax.set_ylabel("Y Distance (km)")
	ax.set_title(f"{day_code}: detected tail ({metadata['angle_deg']:.1f} deg)")
	plt.tight_layout()
	plt.savefig(output_path, dpi=400, bbox_inches="tight")
	plt.close()


def plot_masked_tail(log10_hst, mask_2d, extent, output_path, day_code):
	masked = apply_mask(log10_hst, mask_2d.ravel())
	ny, nx = log10_hst.shape
	x_edges = np.linspace(extent[0], extent[1], nx + 1)
	y_edges = np.linspace(extent[2], extent[3], ny + 1)
	X, Y = np.meshgrid(x_edges, y_edges)

	plt.figure(figsize=(8, 8))
	ax = plt.gca()
	pc = ax.pcolormesh(X, Y, masked, cmap="cividis", shading="auto", vmin=-8, vmax=np.nanmax(log10_hst))
	plt.colorbar(pc, orientation="horizontal", pad=0.1, shrink=0.8, aspect=30, label=r"$\log_{10}$(Pixel Value)")
	ax.set_aspect("equal", adjustable="box")
	ax.set_xlabel("X Distance (km)")
	ax.set_ylabel("Y Distance (km)")
	ax.set_facecolor("black")
	ax.set_title(f"{day_code}: tail-only mask")
	plt.tight_layout()
	plt.savefig(output_path, dpi=300, bbox_inches="tight")
	plt.close()


def process_one(day_code, fits_path, output_dir, args):
	log10_hst, valid, extent, pixel_km, nx, ny = load_hst_arrays(fits_path, day_code)
	mask_1d, mask_2d, seed_2d, metadata = build_tail_mask(
		log10_hst=log10_hst,
		valid=valid,
		pixel_km=pixel_km,
		smooth_sigma=args.smooth_sigma,
		search_length_km=args.search_length_km,
		search_width_km=args.search_width_km,
		mask_width_km=args.mask_width_km,
		radial_start_km=args.radial_start_km,
		angle_samples=args.angle_samples,
		bin_size_km=args.bin_size_km,
		contrast_threshold=args.contrast_threshold,
		mask_threshold_offset=args.mask_threshold_offset,
		seed_radius_km=args.seed_radius_km,
		dilation_iterations=args.dilation_iterations,
		centerline_mode=args.centerline_mode,
		inner_angle_length_km=args.inner_angle_length_km,
		trace_start_km=args.trace_start_km,
		trace_stop_km=args.trace_stop_km,
		trace_bin_size_km=args.trace_bin_size_km,
		trace_half_width_km=args.trace_half_width_km,
		trace_offset_samples=args.trace_offset_samples,
		centerline_smooth_bins=args.centerline_smooth_bins,
		centerline_min_contrast=args.centerline_min_contrast,
	)
	mask_no_nucleus_2d = mask_2d & ~seed_2d
	mask_no_nucleus_1d = mask_no_nucleus_2d.ravel()

	mask_path = os.path.join(output_dir, f"{day_code}_tail_mask.npy")
	overlay_path = os.path.join(output_dir, f"{day_code}_tail_overlay.png")
	masked_path = os.path.join(output_dir, f"{day_code}_tail_mask.png")
	mask_no_nucleus_path = os.path.join(output_dir, f"{day_code}_tail_mask_NuclRm.npy")
	overlay_no_nucleus_path = os.path.join(output_dir, f"{day_code}_tail_overlay_NuclRm.png")
	masked_no_nucleus_path = os.path.join(output_dir, f"{day_code}_tail_mask_NuclRm.png")
	metadata_path = os.path.join(output_dir, f"{day_code}_tail_mask_metadata.json")
	np.save(mask_path, mask_1d)
	np.save(mask_no_nucleus_path, mask_no_nucleus_1d)
	plot_tail_overlay(log10_hst, mask_2d, extent, overlay_path, day_code, metadata)
	plot_masked_tail(log10_hst, mask_2d, extent, masked_path, day_code)
	plot_tail_overlay(log10_hst, mask_no_nucleus_2d, extent, overlay_no_nucleus_path, f"{day_code} no nucleus", metadata)
	plot_masked_tail(log10_hst, mask_no_nucleus_2d, extent, masked_no_nucleus_path, f"{day_code} no nucleus")

	run_metadata = {
		"day_code": day_code,
		"fits_path": fits_path,
		"output_dir": output_dir,
		"parameters": vars(args),
		"image": {
			"shape": [int(ny), int(nx)],
			"pixel_km": float(pixel_km),
			"extent": [float(value) for value in extent],
			"finite_positive_pixels": int(valid.sum()),
		},
		"mask": {
			"selected_pixels": int(mask_1d.sum()),
			"selected_pixels_no_nucleus": int(mask_no_nucleus_1d.sum()),
			"total_pixels": int(mask_1d.size),
			"output_files": {
				"mask": mask_path,
				"mask_no_nucleus": mask_no_nucleus_path,
				"overlay": overlay_path,
				"masked": masked_path,
				"overlay_no_nucleus": overlay_no_nucleus_path,
				"masked_no_nucleus": masked_no_nucleus_path,
			},
		},
		"tail_detection": metadata,
	}
	with open(metadata_path, "w", encoding="utf-8") as f:
		json.dump(run_metadata, f, indent=2, sort_keys=False)

	print(
		f"{day_code}: mask={mask_path} selected={int(mask_1d.sum())} "
		f"mask_no_nucleus={mask_no_nucleus_path} selected_no_nucleus={int(mask_no_nucleus_1d.sum())} "
		f"pixels={mask_1d.size} metadata={metadata_path}"
	)
	return {
		"day_code": day_code,
		"fits_path": fits_path,
		"mask_path": mask_path,
		"mask_no_nucleus_path": mask_no_nucleus_path,
		"overlay_path": overlay_path,
		"masked_path": masked_path,
		"overlay_no_nucleus_path": overlay_no_nucleus_path,
		"masked_no_nucleus_path": masked_no_nucleus_path,
		"metadata_path": metadata_path,
		"shape": (ny, nx),
	}


def main():
	args = parse_args()
	jobs = resolve_jobs(args.day_codes, args.fits_files, args.hst_root)
	failures = []
	for day_code, fits_path in jobs:
		output_dir = os.path.join(args.output_root, day_code, "mask_auto")
		os.makedirs(output_dir, exist_ok=True)
		try:
			process_one(day_code, fits_path, output_dir, args)
		except Exception as exc:
			failures.append((day_code, fits_path, str(exc)))
			print(f"{day_code}: failed for {fits_path}: {exc}")

	if failures:
		raise SystemExit(1)


if __name__ == "__main__":
	main()
