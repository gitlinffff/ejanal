import argparse
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path

from coordinates import position_dict


DEFAULT_DAY_CODE = "day_64.44"
DEFAULT_H5_FILE = (
	"/Users/linfel/didymos/test_tail_extraction/day_64.44_powerlaw_artificial_synthetic/"
	"day_64.44_370-500_step1/I_fit.h5"
)
DEFAULT_OUTPUT_ROOT = "/Users/linfel/didymos/test_tail_extraction"
DEFAULT_DATASET = "intensity"


def parse_args():
	parser = argparse.ArgumentParser(
		description="Interactively draw a polygon mask on a synthetic HDF5 image."
	)
	parser.add_argument("--day-code", default=DEFAULT_DAY_CODE)
	parser.add_argument("--h5-file", default=DEFAULT_H5_FILE)
	parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
	parser.add_argument("--dataset", default=DEFAULT_DATASET)
	parser.add_argument("--xlim", nargs=2, type=float, default=(-5000.0, 5000.0))
	parser.add_argument("--ylim", nargs=2, type=float, default=(-5000.0, 5000.0))
	parser.add_argument(
		"--force-redraw",
		action="store_true",
		help="Ignore any saved mask and redraw the polygon.",
	)
	return parser.parse_args()


def build_output_dir(output_root, day_code, method_name):
	output_dir = os.path.join(output_root, day_code, method_name)
	os.makedirs(output_dir, exist_ok=True)
	return output_dir


def compute_pixel_scale(day_code):
	r_didy_sys_bary = position_dict["Didy_sys_bary"][day_code]
	r_hubble = position_dict["Hubble"][day_code]
	target_distance = np.linalg.norm(r_didy_sys_bary - r_hubble)
	pixel_arcsec = 0.04
	pixel_fov = np.deg2rad(pixel_arcsec / 3600.0)
	return 2.0 * target_distance * np.tan(pixel_fov / 2.0)


def load_h5_image(file_path, day_code, dataset_name=DEFAULT_DATASET):
	with h5py.File(file_path, "r") as h5_file:
		raw_data = np.asarray(h5_file[dataset_name][:], dtype=float)

	raw_data[raw_data < 0] = 0
	raw_data[~np.isfinite(raw_data)] = 0
	log10_data = np.log10(raw_data + 1e-20)

	pixel_km = compute_pixel_scale(day_code)
	ny, nx = raw_data.shape
	x_edges = np.arange(nx + 1, dtype=float) * pixel_km
	y_edges = np.arange(ny + 1, dtype=float) * pixel_km
	x_edges -= x_edges[-1] / 2.0
	y_edges -= y_edges[-1] / 2.0
	extent = [x_edges.min(), x_edges.max(), y_edges.min(), y_edges.max()]
	return raw_data, log10_data, extent, pixel_km


def load_saved_mask(mask_path, image_shape):
	mask_1d = np.load(mask_path)
	if mask_1d.shape != (image_shape[0] * image_shape[1],):
		raise ValueError(
			f"Saved mask shape {mask_1d.shape} does not match image shape {image_shape}."
		)
	return mask_1d.astype(bool)


def prompt_polygon_mask(log10_image, extent, xlim, ylim):
	fig, ax = plt.subplots(figsize=(12, 12))
	ax.imshow(log10_image, origin="lower", cmap="cividis", vmin=-8, vmax=-2, extent=extent)
	ax.set_xlim(*xlim)
	ax.set_ylim(*ylim)
	ax.set_title("Click to define polygon vertices. Press Enter when finished.")
	plt.show(block=False)

	print("Click to define vertices. Press Enter (or middle-click) to complete the polygon.")
	try:
		vertices_km = plt.ginput(n=-1, timeout=180, mouse_add=1, mouse_pop=3, mouse_stop=2)
	finally:
		plt.close(fig)

	if len(vertices_km) < 3:
		raise ValueError("At least 3 polygon points are required.")

	return vertices_km


def polygon_vertices_to_mask(vertices_km, extent, image_shape):
	ny, nx = image_shape
	x_min, x_max, y_min, y_max = extent
	x_range = x_max - x_min
	y_range = y_max - y_min
	vertices_pix = [
		((x_km - x_min) * nx / x_range, (y_km - y_min) * ny / y_range)
		for x_km, y_km in vertices_km
	]
	y_idx, x_idx = np.mgrid[0:ny, 0:nx]
	all_pixels = np.column_stack((x_idx.ravel(), y_idx.ravel()))
	return Path(vertices_pix).contains_points(all_pixels)


def apply_mask(image_2d, mask_1d):
	masked = image_2d.copy()
	masked[~mask_1d.reshape(image_2d.shape)] = np.nan
	return masked


def plot_masked_region(log10_image, mask_1d, extent, output_path, title):
	ny, nx = log10_image.shape
	x_edges = np.linspace(extent[0], extent[1], nx + 1)
	y_edges = np.linspace(extent[2], extent[3], ny + 1)
	X, Y = np.meshgrid(x_edges, y_edges)

	plt.figure(figsize=(8, 8))
	ax = plt.gca()
	pc = ax.pcolormesh(
		X,
		Y,
		apply_mask(log10_image, mask_1d),
		cmap="cividis",
		shading="auto",
		vmin=-8,
		vmax=np.nanmax(log10_image),
	)
	plt.colorbar(
		pc,
		orientation="horizontal",
		pad=0.1,
		shrink=0.8,
		aspect=30,
		label=r"$\log_{10}$(Pixel Value)",
	)
	ax.set_aspect("equal", adjustable="box")
	ax.set_xlabel("X Distance (km)")
	ax.set_ylabel("Y Distance (km)")
	ax.set_facecolor("black")
	ax.set_title(title)
	plt.tight_layout()
	plt.savefig(output_path, dpi=300, bbox_inches="tight")
	plt.close()


def main():
	args = parse_args()
	output_dir = build_output_dir(args.output_root, args.day_code, "polygon_mask")
	mask_path = os.path.join(output_dir, "tail_polygon_mask.npy")
	plot_path = os.path.join(output_dir, "tail_polygon_mask.png")

	_, log10_image, extent, _ = load_h5_image(args.h5_file, args.day_code, args.dataset)
	if os.path.exists(mask_path) and not args.force_redraw:
		mask_1d = load_saved_mask(mask_path, log10_image.shape)
		print(f"Loaded polygon mask from {mask_path}")
	else:
		vertices_km = prompt_polygon_mask(log10_image, extent, args.xlim, args.ylim)
		mask_1d = polygon_vertices_to_mask(vertices_km, extent, log10_image.shape)
		np.save(mask_path, mask_1d)
		print(f"Saved polygon mask to {mask_path}")

	plot_masked_region(
		log10_image,
		mask_1d,
		extent,
		plot_path,
		f"{args.day_code}: polygon tail mask",
	)
	print(f"Saved polygon mask preview to {plot_path}")


if __name__ == "__main__":
	main()
