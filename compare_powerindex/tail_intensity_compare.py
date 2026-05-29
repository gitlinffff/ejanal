import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates

from coordinates import position_dict, day_hstfile_mapping


def load_and_preprocess_fits(filepath, day_key):
	try:
		with fits.open(filepath) as hdul:
			hst_data = hdul[0].data
	except FileNotFoundError:
		print(f"Error: FITS file not found at {filepath}")
		return None, None, None, None

	hst_data[hst_data < 0] = 0
	hst_data[np.isnan(hst_data)] = 0
	log10_hst = np.log10(hst_data + 1e-20)

	r_didy_sys_bary = position_dict["Didy_sys_bary"][day_key]
	r_hubble = position_dict["Hubble"][day_key]
	target_distance = np.linalg.norm(r_didy_sys_bary - r_hubble)

	pixel_arcsec = 0.04
	pixel_fov = np.deg2rad(pixel_arcsec / 3600)
	pixel_km = 2 * target_distance * np.tan(pixel_fov / 2)

	ny, nx = hst_data.shape
	x_km = np.arange(nx + 1) * pixel_km
	y_km = np.arange(ny + 1) * pixel_km
	x_km = x_km - x_km[-1] / 2
	y_km = y_km - y_km[-1] / 2
	extent = [x_km.min(), x_km.max(), y_km.min(), y_km.max()]

	return log10_hst, extent, nx, ny


def load_and_preprocess_h5(file_path, data_name):
	try:
		with h5py.File(file_path, "r") as f:
			loaded_data = f[data_name][:]
	except FileNotFoundError:
		print(f"Error: h5 file not found at {file_path}")
		return None

	return np.log10(loaded_data + 1e-20)


def select_tail_points(image_array, extent):
	fig, ax = plt.subplots(figsize=(12, 12))
	ax.imshow(
		image_array,
		origin="lower",
		cmap="cividis",
		vmin=-8,
		vmax=np.nanmax(image_array),
		extent=extent,
	)
	ax.set_xlim(-1000, 5000)
	ax.set_ylim(-1000, 1000)
	ax.set_xlabel("X Distance (km)")
	ax.set_ylabel("Y Distance (km)")
	ax.set_title("HST Image: Click to define tail line (Start and End)")

	print("--- INSTRUCTIONS ---")
	print("Please click two points on the image:")
	print("1. Start point of the tail axis.")
	print("2. End point of the tail axis.")
	print("--------------------")

	try:
		points = plt.ginput(2, timeout=90)
	except RuntimeError:
		print("\nSelection timed out or window closed.")
		plt.close(fig)
		return None

	if len(points) < 2:
		print("\nError: Did not select two points.")
		plt.close(fig)
		return None

	x_pts = [p[0] for p in points]
	y_pts = [p[1] for p in points]
	ax.scatter(x_pts, y_pts, color="red", s=20)
	ax.plot(x_pts, y_pts, color="red", linestyle="--", alpha=0.3)
	plt.pause(3)
	plt.close(fig)
	return points


def sample_tail_profile(image_array, points, extent, nx, ny, num_samples=500):
	x1_km, y1_km = points[0]
	x2_km, y2_km = points[1]
	x_min, x_max, y_min, y_max = extent

	x1_pix = (x1_km - x_min) * (nx / (x_max - x_min))
	y1_pix = (y1_km - y_min) * (ny / (y_max - y_min))
	x2_pix = (x2_km - x_min) * (nx / (x_max - x_min))
	y2_pix = (y2_km - y_min) * (ny / (y_max - y_min))

	rows = np.linspace(y1_pix, y2_pix, num_samples)
	cols = np.linspace(x1_pix, x2_pix, num_samples)
	coords = [rows, cols]

	distance_km = np.sqrt(
		(np.linspace(x1_km, x2_km, num_samples) - x1_km) ** 2
		+ (np.linspace(y1_km, y2_km, num_samples) - y1_km) ** 2
	)
	intensity_profile = map_coordinates(image_array, coords, order=1)
	return distance_km, intensity_profile


def measure_tail_intensity(image_arrays, labels, points, extent, nx, ny, output_dir, remark):
	profiles = [sample_tail_profile(image_array, points, extent, nx, ny) for image_array in image_arrays]
	distance_km = profiles[0][0]

	plt.figure(figsize=(10, 2.5))
	font_size = 12
	styles = [
		({"color": "#1E104E", "linestyle": "-"}, 1.6),
		({"color": "#FF653F", "linestyle": "--"}, 1.6),
		({"color": "#67C090", "linestyle": "-."}, 1.4),
	]

	for (_, intensity_profile), label, (style_kwargs, linewidth) in zip(profiles, labels, styles):
		plt.plot(distance_km, intensity_profile, linewidth=linewidth, label=label, **style_kwargs)

	plt.xlabel("Distance Along Tail (km)", fontsize=font_size + 2)
	plt.ylabel(r"($\log_{10}$ Pixel Value)", fontsize=font_size)
	plt.ylim(bottom=-15)
	plt.grid(True, linestyle="--", alpha=0.7)
	plt.legend(fontsize=font_size)
	plt.savefig(os.path.join(output_dir, f"tail_scan_{remark}.png"), dpi=300, bbox_inches="tight")
	plt.close()


def main():
	day_code = "day_64.44"
	remark = ""
	fit_root_dir = f"/Users/linfel/didymos/longterm_anal/{day_code}_fabio_BldRm_NuclRm_CstAlbd_Lst2Optm"
	moreno_root_dir = f"/Users/linfel/didymos/longterm_anal/{day_code}_powerlaw_constrained_fit_NuclRm"
	start = 380
	stops = [480, 490, 500]
	steps = [1,2,4,8]
	run_names = [
			f"{day_code}_{start}-{stop}_step{step}"
			for stop in stops
			for step in steps
	]

	hst_path = os.path.join("/Users/linfel/didymos/hst_raw_JianyangLi", day_hstfile_mapping[day_code])
	log10_hst, extent, nx, ny = load_and_preprocess_fits(hst_path, day_code)
	if log10_hst is None:
		raise SystemExit("Error: failed to load HST image.")

	points = select_tail_points(log10_hst, extent)
	if points is None:
		raise SystemExit("Error: failed to select tail points.")

	for run_name in run_names:
		fit_dir = os.path.join(fit_root_dir, run_name)
		moreno_dir = os.path.join(moreno_root_dir, run_name)
		fit_path = os.path.join(fit_dir, "I_fit.h5")
		synthesized_path = os.path.join(moreno_dir, "I_fit.h5")

		log10_fit = load_and_preprocess_h5(fit_path, "intensity")
		log10_synthesized = load_and_preprocess_h5(synthesized_path, "intensity")
		if log10_fit is None or log10_synthesized is None:
			print(f"Skipping {run_name}: missing image data.")
			continue

		if log10_hst.shape != log10_fit.shape or log10_hst.shape != log10_synthesized.shape:
			print(
				f"Skipping {run_name}: shape mismatch. "
				f"HST={log10_hst.shape}, fit={log10_fit.shape}, synthesized={log10_synthesized.shape}"
			)
			continue

		measure_tail_intensity(
			image_arrays=[log10_hst, log10_fit, log10_synthesized],
			labels=["HST observation", "Our model fit", "Moreno's broken power law"],
			points=points,
			extent=extent,
			nx=nx,
			ny=ny,
			output_dir=moreno_dir,
			remark=remark,
		)


if __name__ == "__main__":
	main()
