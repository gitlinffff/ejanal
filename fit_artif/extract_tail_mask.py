import argparse
import json
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label, map_coordinates

from draw_polygon_mask import (
	DEFAULT_DATASET,
	DEFAULT_DAY_CODE,
	DEFAULT_H5_FILE,
	DEFAULT_OUTPUT_ROOT,
	build_output_dir,
	load_h5_image,
)


def parse_args():
	parser = argparse.ArgumentParser(
		description="Extract comet tail masks from one or more synthetic HDF5 images."
	)
	parser.add_argument("--day-codes", nargs="+", default=[DEFAULT_DAY_CODE])
	parser.add_argument("--h5-files", nargs="+", default=[DEFAULT_H5_FILE])
	parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
	parser.add_argument("--dataset", default=DEFAULT_DATASET)
	parser.add_argument("--smooth-sigma", type=float, default=1.5)
	parser.add_argument("--search-length-km", type=float, default=5000.0)
	parser.add_argument("--search-width-km", type=float, default=120.0)
	parser.add_argument("--mask-width-km", type=float, default=110.0)
	parser.add_argument("--radial-start-km", type=float, default=60.0)
	parser.add_argument("--angle-samples", type=int, default=361)
	parser.add_argument("--bin-size-km", type=float, default=125.0)
	parser.add_argument("--contrast-threshold", type=float, default=0.35)
	parser.add_argument("--mask-threshold-offset", type=float, default=0.25)
	parser.add_argument("--seed-radius-km", type=float, default=40.0)
	parser.add_argument("--dilation-iterations", type=int, default=2)
	return parser.parse_args()


def resolve_jobs(day_codes, h5_files):
	if len(h5_files) not in (1, len(day_codes)):
		raise ValueError("--h5-files must have length 1 or match --day-codes.")
	if len(h5_files) == 1 and len(day_codes) > 1:
		h5_files = h5_files * len(day_codes)
	return list(zip(day_codes, h5_files))


def load_h5_arrays(filepath, day_code, dataset_name):
	raw_h5, log10_h5, extent, pixel_km = load_h5_image(filepath, day_code, dataset_name)
	valid = raw_h5 > 0
	ny, nx = log10_h5.shape
	return log10_h5, valid, extent, pixel_km, nx, ny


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


def build_tail_mask(log10_h5, valid, pixel_km, smooth_sigma, search_length_km, search_width_km,
					mask_width_km, radial_start_km, angle_samples, bin_size_km,
					contrast_threshold, mask_threshold_offset, seed_radius_km,
					dilation_iterations):
	smoothed = gaussian_filter(log10_h5, smooth_sigma)
	nucleus_rc = np.unravel_index(np.nanargmax(smoothed), smoothed.shape)
	search_length_px = max(10.0, search_length_km / pixel_km)
	search_width_px = max(2.0, search_width_km / pixel_km)
	mask_width_px = max(2.0, mask_width_km / pixel_km)
	radial_start_px = max(2.0, radial_start_km / pixel_km)
	seed_radius_px = max(2.0, seed_radius_km / pixel_km)
	angle = estimate_tail_angle(
		smoothed, nucleus_rc, search_length_px, search_width_px, radial_start_px, angle_samples
	)

	cy, cx = nucleus_rc
	y_idx, x_idx = np.indices(log10_h5.shape)
	dx = x_idx - cx
	dy = y_idx - cy
	along = dx * np.cos(angle) + dy * np.sin(angle)
	perp = -dx * np.sin(angle) + dy * np.cos(angle)

	bin_size_px = max(4.0, bin_size_km / pixel_km)
	bin_edges = np.arange(0.0, search_length_px + bin_size_px, bin_size_px)
	profile = []
	background = []
	for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
		core = (along >= lo) & (along < hi) & (np.abs(perp) <= mask_width_px) & valid
		side = (along >= lo) & (along < hi) & (np.abs(perp) >= 2 * mask_width_px) & (np.abs(perp) <= 4 * mask_width_px) & valid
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
	corridor = (along >= 0) & (along <= tail_length_px) & (np.abs(perp) <= mask_width_px) & valid
	binary = corridor & (smoothed >= local_threshold)
	seed = (dx * dx + dy * dy) <= seed_radius_px ** 2
	labeled, _ = label(binary)
	seed_labels = np.unique(labeled[seed & (labeled > 0)])
	tail_mask_2d = np.isin(labeled, seed_labels)
	tail_mask_2d = binary_dilation(tail_mask_2d, iterations=dilation_iterations) & corridor
	tail_mask_2d |= seed

	metadata = {
		"nucleus_rc": (int(cy), int(cx)),
		"angle_deg": float(np.degrees(angle)),
		"tail_length_km": float(tail_length_px * pixel_km),
		"mask_width_km": float(mask_width_px * pixel_km),
		"seed_radius_km": float(seed_radius_px * pixel_km),
	}
	return tail_mask_2d.ravel(), tail_mask_2d, seed, metadata


def apply_mask(image_2d, mask_1d):
	mask_2d = mask_1d.reshape(image_2d.shape)
	masked = image_2d.copy()
	masked[~mask_2d] = np.nan
	return masked


def plot_tail_overlay(log10_h5, mask_2d, extent, output_path, title, metadata):
	ny, nx = log10_h5.shape
	x_edges = np.linspace(extent[0], extent[1], nx + 1)
	y_edges = np.linspace(extent[2], extent[3], ny + 1)
	X, Y = np.meshgrid(x_edges, y_edges)

	plt.figure(figsize=(8, 8))
	ax = plt.gca()
	pc = ax.pcolormesh(X, Y, log10_h5, cmap="cividis", shading="auto", vmin=-8, vmax=np.nanmax(log10_h5))
	ax.contour(X[:-1, :-1], Y[:-1, :-1], mask_2d.astype(float), levels=[0.5], colors="red", linewidths=0.8)
	plt.colorbar(pc, orientation="horizontal", pad=0.1, shrink=0.8, aspect=30, label=r"$\log_{10}$(Pixel Value)")
	ax.set_aspect("equal", adjustable="box")
	ax.set_xlabel("X Distance (km)")
	ax.set_ylabel("Y Distance (km)")
	ax.set_title(f"{title} ({metadata['angle_deg']:.1f} deg)")
	plt.tight_layout()
	plt.savefig(output_path, dpi=400, bbox_inches="tight")
	plt.close()


def plot_masked_tail(log10_h5, mask_2d, extent, output_path, title):
	masked = apply_mask(log10_h5, mask_2d.ravel())
	ny, nx = log10_h5.shape
	x_edges = np.linspace(extent[0], extent[1], nx + 1)
	y_edges = np.linspace(extent[2], extent[3], ny + 1)
	X, Y = np.meshgrid(x_edges, y_edges)

	plt.figure(figsize=(8, 8))
	ax = plt.gca()
	pc = ax.pcolormesh(X, Y, masked, cmap="cividis", shading="auto", vmin=-8, vmax=np.nanmax(log10_h5))
	plt.colorbar(pc, orientation="horizontal", pad=0.1, shrink=0.8, aspect=30, label=r"$\log_{10}$(Pixel Value)")
	ax.set_aspect("equal", adjustable="box")
	ax.set_xlabel("X Distance (km)")
	ax.set_ylabel("Y Distance (km)")
	ax.set_facecolor("black")
	ax.set_title(title)
	plt.tight_layout()
	plt.savefig(output_path, dpi=300, bbox_inches="tight")
	plt.close()


def process_one(day_code, h5_path, output_root, args):
	log10_h5, valid, extent, pixel_km, nx, ny = load_h5_arrays(h5_path, day_code, args.dataset)
	mask_1d, mask_2d, seed_2d, metadata = build_tail_mask(
		log10_h5=log10_h5,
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
	)
	mask_no_nucleus_2d = mask_2d & ~seed_2d
	mask_no_nucleus_1d = mask_no_nucleus_2d.ravel()

	output_dir = build_output_dir(output_root, day_code, "auto_mask")
	mask_path = os.path.join(output_dir, "tail_mask_NuclOn.npy")
	mask_no_nucleus_path = os.path.join(output_dir, "tail_mask_NuclRm.npy")
	overlay_path = os.path.join(output_dir, "tail_overlay_NuclOn.png")
	masked_path = os.path.join(output_dir, "tail_masked_NuclOn.png")
	overlay_no_nucleus_path = os.path.join(output_dir, "tail_overlay_NuclRm.png")
	masked_no_nucleus_path = os.path.join(output_dir, "tail_masked_NuclRm.png")
	metadata_path = os.path.join(output_dir, "tail_mask_metadata.json")

	np.save(mask_path, mask_1d)
	np.save(mask_no_nucleus_path, mask_no_nucleus_1d)
	with open(metadata_path, "w", encoding="utf-8") as handle:
		json.dump({"day_code": day_code, "h5_file": h5_path, "shape": [ny, nx], **metadata}, handle, indent=2)

	plot_tail_overlay(log10_h5, mask_2d, extent, overlay_path, f"{day_code}: detected tail", metadata)
	plot_masked_tail(log10_h5, mask_2d, extent, masked_path, f"{day_code}: tail-only mask")
	plot_tail_overlay(log10_h5, mask_no_nucleus_2d, extent, overlay_no_nucleus_path,
	                  f"{day_code}: detected tail without nucleus", metadata)
	plot_masked_tail(log10_h5, mask_no_nucleus_2d, extent, masked_no_nucleus_path, f"{day_code}: tail-only mask without nucleus")

	print(
		f"{day_code}: mask={mask_path} selected={int(mask_1d.sum())} "
		f"mask_no_nucleus={mask_no_nucleus_path} selected_no_nucleus={int(mask_no_nucleus_1d.sum())} "
		f"pixels={mask_1d.size} angle_deg={metadata['angle_deg']:.2f} "
		f"tail_length_km={metadata['tail_length_km']:.1f}"
	)


def main():
	args = parse_args()
	failures = []
	for day_code, h5_path in resolve_jobs(args.day_codes, args.h5_files):
		try:
			process_one(day_code, h5_path, args.output_root, args)
		except Exception as exc:
			failures.append((day_code, h5_path, str(exc)))
			print(f"{day_code}: failed for {h5_path}: {exc}")

	if failures:
		raise SystemExit(1)


if __name__ == "__main__":
	main()
