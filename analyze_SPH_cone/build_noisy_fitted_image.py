#!/usr/bin/env python3
"""Build a fitted 2D dust image and add HST background plus Gaussian noise."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import h5py
import numpy as np
from astropy.io import fits

import fit_transverse_profile as profile_fit


HERE = Path(__file__).resolve().parent
ROOT = profile_fit.ROOT


def load_fitted_weights(folder: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Load run numbers, effective w_r, and the fitted q_sk matrix."""
	with (folder / "w_vperp_r.csv").open(newline="") as handle:
		rows = list(csv.DictReader(handle))
	if not rows:
		raise ValueError(f"No fitted weights found in {folder / 'w_vperp_r.csv'}")

	runs = np.array(sorted({int(row["run_number"]) for row in rows}))
	bins = np.array(sorted({int(row["vperp_bin"]) for row in rows}))
	if not np.array_equal(bins, np.arange(len(bins))):
		raise ValueError("v_perp bin indices must be consecutive and start at zero")
	lookup = {(int(row["run_number"]), int(row["vperp_bin"])): row for row in rows}
	if len(lookup) != len(runs) * len(bins):
		raise ValueError("w_vperp_r.csv is not a complete run-by-v_perp-bin table")

	effective_weights = np.empty(len(runs))
	q = np.empty((len(runs), len(bins)))
	for j, run in enumerate(runs):
		effective_weights[j] = float(lookup[run, 0]["effective_w_r"])
		for k in bins:
			row = lookup[run, int(k)]
			if not np.isclose(float(row["effective_w_r"]), effective_weights[j]):
				raise ValueError(f"Inconsistent effective_w_r for run {run}")
			q[j, k] = float(row["q_vperp_r"])
	if np.any(~np.isfinite(q)) or np.any(q < 0.0):
		raise ValueError("Fitted q_sk values must be finite and nonnegative")
	return runs, effective_weights, q


def load_case_settings(folder: Path) -> dict:
	cache_path = folder / "transverse_basis_profiles.npz"
	if not cache_path.exists():
		raise FileNotFoundError(f"Fit cache is required to recover projection settings: {cache_path}")
	with np.load(cache_path) as cache:
		return json.loads(cache["settings"].item())


def infer_day_code(folder: Path) -> str:
	summary_path = folder.parent / "transverse_profile_fit_summary.json"
	if summary_path.exists():
		return json.loads(summary_path.read_text())["day_code"]
	match = re.search(r"day_\d+(?:\.\d+)?", str(folder))
	if not match:
		raise ValueError(f"Could not infer day code from {folder}")
	return match.group(0)


def image_grid(day_code: str, hst_path: Path) -> tuple[np.ndarray, np.ndarray, float]:
	"""Return HST-centered pixel edges without loading or plotting the full observation."""
	with fits.open(hst_path) as hdul:
		shape = np.asarray(hdul[0].data).shape
	if len(shape) != 2:
		raise ValueError(f"Expected a 2D HST image, found shape {shape}")
	ny, nx = shape
	positions = profile_fit.common.image_fit.position_dict
	distance_km = np.linalg.norm(positions["Didy_sys_bary"][day_code] - positions["Hubble"][day_code])
	pixel_km = 2.0 * distance_km * np.tan(np.radians(0.04 / 3600.0) / 2.0)
	x_edges = (np.arange(nx + 1) - nx / 2.0) * pixel_km
	y_edges = (np.arange(ny + 1) - ny / 2.0) * pixel_km
	return x_edges, y_edges, float(pixel_km)


def add_background_and_noise(
	dust_image: np.ndarray, background: float, noise_std: float, seed: int,
) -> np.ndarray:
	if noise_std < 0.0:
		raise ValueError("noise_std must be nonnegative")
	rng = np.random.default_rng(seed)
	return dust_image + background + rng.normal(0.0, noise_std, dust_image.shape)


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("vperp_folder", type=Path,
		help="Fitted vperp_bins_* folder containing w_vperp_r.csv")
	parser.add_argument("--random-seed", type=int, default=42)
	parser.add_argument("--background-level", type=float,
		help="Override the method-1 background level")
	parser.add_argument("--noise-std", type=float,
		help="Override the method-1 pixel noise standard deviation")
	parser.add_argument("--background-path", type=Path)
	parser.add_argument("--velocity-reference", type=Path)
	parser.add_argument("--simulation-dir", type=Path)
	parser.add_argument("--hst-path", type=Path)
	parser.add_argument("--output-dir", type=Path)
	return parser.parse_args()


def main() -> None:
	args = parse_args()
	folder = args.vperp_folder.resolve()
	output_dir = args.output_dir or folder / "final_image_with_background_noise"
	output_dir.mkdir(parents=True, exist_ok=True)

	day_code = infer_day_code(folder)
	runs, effective_weights, q = load_fitted_weights(folder)
	settings = load_case_settings(folder)
	if runs.tolist() != settings["runs"]:
		raise ValueError("Run numbers in w_vperp_r.csv do not match the fit cache")

	velocity_reference = args.velocity_reference or Path(settings["reference"])
	reference = profile_fit.common.load_velocity_bins(velocity_reference)
	velocity_bins = profile_fit.velocity_bins_from_reference(reference, q.shape[1])
	simulation_dir = args.simulation_dir or ROOT / "data_high_longterm_snapshot_data" / f"{day_code}_interp"
	hst_path = args.hst_path or ROOT / "hst_raw_JianyangLi" / profile_fit.common.image_fit.day_hstfile_mapping[day_code]
	x_edges, y_edges, pixel_km = image_grid(day_code, hst_path)

	background_path = args.background_path or (
		ROOT / "hst_noise_analysis" / f"{day_code}_bg_noise_dilate1_tailmask_new"
		/ "background_noise_method_comparison.csv")
	measured_background, measured_noise = profile_fit.common.read_background(background_path)
	background = measured_background if args.background_level is None else args.background_level
	noise_std = measured_noise if args.noise_std is None else args.noise_std

	dust_image = profile_fit.build_final_image(
		runs, simulation_dir, velocity_bins, x_edges, y_edges, effective_weights, q,
		bool(settings["psf"]), float(settings["psf_sigma_px"]))
	noisy_image = add_background_and_noise(dust_image, background, noise_std, args.random_seed)

	h5_path = output_dir / "I_fit_vperp_background_noise.h5"
	with h5py.File(h5_path, "w") as handle:
		dataset = handle.create_dataset("intensity", data=noisy_image, compression="gzip", compression_opts=4)
		handle.create_dataset("dust_intensity", data=dust_image, compression="gzip", compression_opts=4)
		dataset.attrs["day_code"] = day_code
		dataset.attrs["source_vperp_folder"] = str(folder)
		dataset.attrs["background_level"] = background
		dataset.attrs["noise_std"] = noise_std
		dataset.attrs["random_seed"] = args.random_seed
		dataset.attrs["vperp_bin_count"] = q.shape[1]
		dataset.attrs["convolve_psf"] = bool(settings["psf"])
		dataset.attrs["psf_sigma_px"] = float(settings["psf_sigma_px"])

	png_path = output_dir / "I_fit_vperp_background_noise.png"
	profile_fit.common.image_fit.plot_fitted_image(noisy_image.copy(), pixel_km, -8, str(png_path))
	summary = {
		"day_code": day_code, "source_vperp_folder": str(folder),
		"run_numbers": runs.tolist(), "vperp_bin_count": int(q.shape[1]),
		"background_level": background, "noise_std": noise_std,
		"random_seed": args.random_seed,
		"psf": {"enabled": bool(settings["psf"]), "sigma_px": float(settings["psf_sigma_px"])},
		"outputs": {"h5": str(h5_path), "png": str(png_path)},
	}
	(output_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
	print(f"Background level: {background:.8e}")
	print(f"Noise std: {noise_std:.8e}")
	print(f"Outputs: {output_dir}")


if __name__ == "__main__":
	main()
