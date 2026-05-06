import argparse
import os
import pickle

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

G = 6.6743e-11  # m^3 / kg / s^2
M_SYSTEM = 5.5e11  # kg
MU = G * M_SYSTEM
SPEED_DSB_MAX = 0.2504  # m/s


def load_particle_data(filepath):
	try:
		with open(filepath, "rb") as f:
			return pickle.load(f)
	except FileNotFoundError:
		print(f"Error: file not found at {filepath}", flush=True)
		return None


def get_vars(filepath):
	"""
	Get particle variables in the DSB frame for one snapshot.
	Semimajor axis is only defined for bound particles with 0 <= e < 1.
	"""
	data = load_particle_data(filepath)
	if data is None:
		return None

	p_t = data["p_t"][0]
	dust_data = p_t[4:]
	r_dust = dust_data[:, 1:4]
	v_dust = dust_data[:, 4:7]
	ids = dust_data[:, 0].astype(np.int64)

	speed_dsb = np.linalg.norm(v_dust, axis=1)
	dist_dsb_km = np.linalg.norm(r_dust, axis=1) / 1e3

	r_norm = np.linalg.norm(r_dust, axis=1)
	h_vec = np.cross(r_dust, v_dust)
	e_vec = np.cross(v_dust, h_vec) / MU - r_dust / r_norm[:, np.newaxis]
	e_dsb = np.linalg.norm(e_vec, axis=1)

	a = np.full_like(e_dsb, np.nan, dtype=float)
	bound_mask = (e_dsb >= 0.0) & (e_dsb < 1.0)
	if np.any(bound_mask):
		specific_energy = 0.5 * np.sum(v_dust[bound_mask] ** 2, axis=1) - MU / r_norm[bound_mask]
		valid_energy = specific_energy < 0.0
		a_bound = np.full(np.count_nonzero(bound_mask), np.nan, dtype=float)
		a_bound[valid_energy] = -MU / (2.0 * specific_energy[valid_energy])
		a[bound_mask] = a_bound / 1e3  # km

	df = pd.DataFrame(
		{
			"ids": ids,
			"e_dsb": e_dsb,
			"dist_dsb_km": dist_dsb_km,
			"speed_dsb": speed_dsb,
			"a_dsb_km": a,
		}
	)
	return df.set_index("ids")


def process_data(data_dir, run_idx, t0_df, speed_limit=SPEED_DSB_MAX):
	"""
	Get the later-epoch particle subset whose initial T0 speed_dsb is below the threshold.
	"""
	filepath = os.path.join(data_dir, f"{run_idx:03d}_snapshots.pkl")
	data = load_particle_data(filepath)
	if data is None:
		return None

	t_df = get_vars(filepath)
	if t_df is None:
		return None

	current_ids = data["p_t"][0][4:, 0].astype(np.int64)
	common_ids = t0_df.index.intersection(current_ids)
	t0_subset = t0_df.loc[common_ids]
	t0_subset = t0_subset[t0_subset["speed_dsb"] < speed_limit]
	n_t0_speed_lt = len(t0_subset)

	if t0_subset.empty:
		return pd.DataFrame(), float(data["radius_dust"]), float(data["day"][0]), 0

	t_subset = t_df.loc[t0_subset.index].copy()
	t_subset["t0_speed_dsb"] = t0_subset["speed_dsb"]
	t_subset["radius_m"] = float(data["radius_dust"])
	t_subset["day"] = float(data["day"][0])
	t_subset["run_idx"] = run_idx
	return t_subset, float(data["radius_dust"]), float(data["day"][0]), n_t0_speed_lt


def plot_e_dist_density(e_vals, a_vals_km, title, out_path):
	"""
	Plot density on the eccentricity-semimajor axis plane.
	Only finite semimajor-axis values should be passed in.
	"""
	plt.figure(figsize=(8, 6))

	e_min, e_max = 0.0, 1.0
	a_min = max(np.nanmin(a_vals_km), 1e-3)
	a_max = np.nanmax(a_vals_km)

	plt.hist2d(
		e_vals,
		a_vals_km,
		bins=[240, 220],
		range=[[e_min, e_max], [a_min, a_max]],
		cmap="viridis",
		norm=colors.LogNorm(),
	)

	plt.colorbar(label="Particle Density (log scale)")
	plt.xlabel("Eccentricity")
	plt.ylabel("Semimajor Axis (km)")
	plt.title(title)
	plt.yscale("log")
	plt.xlim(e_min, e_max)
	plt.grid(True, alpha=0.2)
	plt.tight_layout()
	plt.savefig(out_path, dpi=300, bbox_inches="tight")
	plt.close()


def plot_radius_semimajor(summary_df, out_path, speed_limit):
	"""
	Visualize particle size versus semimajor axis using per-size summary statistics.
	"""
	plot_df = summary_df[(summary_df["n_bound"] > 0) & np.isfinite(summary_df["a_median_km"])].copy()
	if plot_df.empty:
		print("Skip size-semimajor plot: no bound particles.", flush=True)
		return

	plt.figure(figsize=(8, 6))
	plt.loglog(
		plot_df["radius_m"],
		plot_df["a_median_km"],
		"o-",
		label="Median semimajor axis",
	)
	plt.loglog(
		plot_df["radius_m"],
		plot_df["a_mean_km"],
		"s--",
		alpha=0.8,
		label="Mean semimajor axis",
	)
	plt.xlabel("Particle Radius (m)")
	plt.ylabel("Semimajor Axis (km)")
	plt.title(rf"Bound-Particle Semimajor Axis for T0 $v_{{DSB}} < {speed_limit}$ m/s")
	plt.grid(True, which="both", ls="--", linewidth=0.5, alpha=0.5)
	plt.legend()
	plt.tight_layout()
	plt.savefig(out_path, dpi=300, bbox_inches="tight")
	plt.close()


def plot_radius_speed(summary_df, out_path, speed_limit):
	"""
	Visualize particle size versus mean speed for the filtered later-epoch subset.
	"""
	plot_df = summary_df[np.isfinite(summary_df["speed_mean_mps"])].copy()
	if plot_df.empty:
		print("Skip size-speed plot: no valid speed values.", flush=True)
		return

	plt.figure(figsize=(8, 6))
	plt.loglog(
		plot_df["radius_m"],
		plot_df["speed_mean_mps"],
		"o-",
		label="Mean speed at epoch T",
	)
	plt.loglog(
		plot_df["radius_m"],
		plot_df["t0_speed_mean_mps"],
		"s--",
		alpha=0.8,
		label="Mean speed at T0",
	)
	plt.xlabel("Particle Radius (m)")
	plt.ylabel("Mean Speed (m/s)")
	plt.title(rf"Particle Size vs Mean Speed for T0 $v_{{DSB}} < {speed_limit}$ m/s")
	plt.grid(True, which="both", ls="--", linewidth=0.5, alpha=0.5)
	plt.legend()
	plt.tight_layout()
	plt.savefig(out_path, dpi=300, bbox_inches="tight")
	plt.close()


def summarize_by_size(all_df):
	rows = []
	for radius_m, group in all_df.groupby("radius_m", sort=True):
		rows.append(
			{
				"radius_m": radius_m,
				"n_selected": len(group),
				"n_bound": int(np.isfinite(group["a_dsb_km"]).sum()),
				"a_median_km": float(np.nanmedian(group["a_dsb_km"])),
				"a_mean_km": float(np.nanmean(group["a_dsb_km"])),
				"e_median": float(np.nanmedian(group["e_dsb"])),
				"speed_mean_mps": float(np.nanmean(group["speed_dsb"])),
				"speed_median_mps": float(np.nanmedian(group["speed_dsb"])),
				"t0_speed_mean_mps": float(np.nanmean(group["t0_speed_dsb"])),
			}
		)
	return pd.DataFrame(rows)


def main():
	parser = argparse.ArgumentParser(
		description="Analyze eccentricity and semimajor axis for particles filtered by T0 speed_dsb."
	)
	parser.add_argument("--data-dir", required=True, help="Directory containing later-epoch snapshot files.")
	parser.add_argument("--t0-file", required=True, help="Path to the day_0 snapshot file.")
	parser.add_argument("--start", type=int, required=True, help="First run index.")
	parser.add_argument("--stop", type=int, required=True, help="Last run index, inclusive.")
	parser.add_argument("--step", type=int, default=1, help="Run index step.")
	parser.add_argument("--output-dir", required=True, help="Directory for output files.")
	parser.add_argument(
		"--speed-limit",
		type=float,
		default=SPEED_DSB_MAX,
		help="Keep particles whose T0 speed_dsb is below this threshold.",
	)
	args = parser.parse_args()

	os.makedirs(args.output_dir, exist_ok=True)
	t0_df = get_vars(args.t0_file)
	run_numbers = range(args.start, args.stop + 1, args.step)

	all_frames = []
	report_rows = []

	for run_idx in run_numbers:
		result = process_data(args.data_dir, run_idx, t0_df, speed_limit=args.speed_limit)
		if result is None:
			continue

		t_subset, radius_m, day, n_t0_speed_lt = result
		if t_subset.empty:
			report_rows.append(
				{
					"run_idx": run_idx,
					"day": day,
					"radius_m": radius_m,
					"n_t0_speed_lt_0p2504": n_t0_speed_lt,
					"n_selected": 0,
					"n_bound_e_lt_1": 0,
					"bound_to_t0_speed_lt_ratio": np.nan,
				}
			)
			continue

		all_frames.append(t_subset)
		n_bound = int(np.isfinite(t_subset["a_dsb_km"]).sum())
		bound_ratio = n_bound / n_t0_speed_lt if n_t0_speed_lt > 0 else np.nan
		report_rows.append(
			{
				"run_idx": run_idx,
				"day": day,
				"radius_m": radius_m,
				"n_t0_speed_lt_0p2504": n_t0_speed_lt,
				"n_selected": len(t_subset),
				"n_bound_e_lt_1": n_bound,
				"bound_to_t0_speed_lt_ratio": bound_ratio,
			}
		)
		print(
			f"run {run_idx:03d} radius={radius_m:.8e} m  "
			f"t0_speed<limit={n_t0_speed_lt}  selected={len(t_subset)}  "
			f"bound(e<1)={n_bound}  ratio={bound_ratio:.6f}",
			flush=True,
		)

	report_df = pd.DataFrame(report_rows).sort_values("radius_m").reset_index(drop=True)
	report_path = os.path.join(args.output_dir, "size_eccentricity_report.csv")
	report_df.to_csv(report_path, index=False)
	print(f"Saved report: {report_path}", flush=True)

	if not all_frames:
		print("No filtered particles found in the requested run range.", flush=True)
		return

	all_df = pd.concat(all_frames, axis=0)
	bound_df = all_df[np.isfinite(all_df["a_dsb_km"])].copy()

	if not bound_df.empty:
		plot_e_dist_density(
			bound_df["e_dsb"].to_numpy(),
			bound_df["a_dsb_km"].to_numpy(),
			rf"Eccentricity-Semimajor Axis Density ($T_0$ $v_{{DSB}} < {args.speed_limit}$ m/s)",
			os.path.join(args.output_dir, "ecc_semimajor_density.png"),
		)

	summary_df = summarize_by_size(all_df)
	summary_path = os.path.join(args.output_dir, "size_semimajor_summary.csv")
	summary_df.to_csv(summary_path, index=False)
	print(f"Saved summary: {summary_path}", flush=True)

	plot_radius_semimajor(
		summary_df,
		os.path.join(args.output_dir, "radius_semimajor_relation.png"),
		args.speed_limit,
	)
	plot_radius_speed(
		summary_df,
		os.path.join(args.output_dir, "radius_speed_relation.png"),
		args.speed_limit,
	)


if __name__ == "__main__":
	main()
