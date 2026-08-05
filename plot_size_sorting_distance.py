import argparse
import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SPEED_DSB_MAX = 0.2504  # m/s
PLOT_NAME = "distance_radius_multi_epoch.png"
OKABE_ITO_COLORS = [
	"#0072B2",  # blue
	"#D55E00",  # vermillion
	"#009E73",  # bluish green
	"#CC79A7",  # reddish purple
	"#E69F00",  # orange
	"#56B4E9",  # sky blue
	"#F0E442",  # yellow
	"#000000",  # black
]


def load_particle_data(filepath):
	try:
		with open(filepath, "rb") as f:
			return pickle.load(f)
	except FileNotFoundError:
		print(f"Error: file not found at {filepath}", flush=True)
		return None


def get_t0_speed_dsb(t0_file):
	"""
	Return a DataFrame indexed by dust particle ID with T0 speed relative to DSB.
	"""
	data = load_particle_data(t0_file)
	if data is None:
		raise FileNotFoundError(t0_file)

	p_t0 = data["p_t"][0]
	dust = p_t0[4:]

	df = pd.DataFrame(
		{
			"ids": dust[:, 0].astype(np.int64),
			"speed_dsb": np.linalg.norm(dust[:, 4:7], axis=1),
		}
	)
	return df.set_index("ids")


def compute_filtered_cloud_distance(snapshot_file, t0_df, day_code, speed_limit=SPEED_DSB_MAX):
	"""
	For one single-size dataset at a later epoch:
	1. keep particles whose T0 speed relative to DSB is below `speed_limit`
	2. compute the centroid distance of that subset to DSB

	Returns a dict with radius and distance metrics for CSV export.
	"""
	data = load_particle_data(snapshot_file)
	if data is None:
		return None

	particles = data["p_t"][0]
	dust = particles[4:]
	dust_ids = dust[:, 0].astype(np.int64)

	t0_subset = t0_df.loc[t0_df.index.intersection(dust_ids)]
	t0_subset = t0_subset[t0_subset["speed_dsb"] < speed_limit]

	if t0_subset.empty:
		return {
			"run_idx": int(os.path.basename(snapshot_file).split("_")[0]),
			"day_code": day_code,
			"day": np.nan,
			"radius_m": float(data["radius_dust"]),
			"n_total": int(len(dust_ids)),
			"n_selected": 0,
			"speed_dsb_max_mps": speed_limit,
			"distance_centroid_m": np.nan,
			"distance_mean_particle_m": np.nan,
			"distance_variance_particle_m2": np.nan,
		}

	selected_mask = np.isin(dust_ids, t0_subset.index.to_numpy())
	r_selected = dust[selected_mask, 1:4]

	# Preserve the original "cloud distance" idea through centroid distance.
	cloud_centroid = np.mean(r_selected, axis=0)
	distance_centroid = np.linalg.norm(cloud_centroid)

	# Also record the mean particle distance for inspection.
	particle_distances = np.linalg.norm(r_selected, axis=1)
	distance_mean_particle = np.mean(particle_distances)
	distance_variance_particle = np.var(particle_distances)

	return {
		"run_idx": int(os.path.basename(snapshot_file).split("_")[0]),
		"day_code": day_code,
		"day": float(data["day"][0]) if "day" in data else np.nan,
		"radius_m": float(data["radius_dust"]),
		"n_total": int(len(dust_ids)),
		"n_selected": int(len(r_selected)),
		"speed_dsb_max_mps": speed_limit,
		"distance_centroid_m": float(distance_centroid),
		"distance_mean_particle_m": float(distance_mean_particle),
		"distance_variance_particle_m2": float(distance_variance_particle),
	}


def process_day(day_code, data_dir, run_numbers, t0_df, speed_limit=SPEED_DSB_MAX):
	rows = []
	for run_idx in run_numbers:
		snapshot_file = os.path.join(data_dir, f"{run_idx:03d}_snapshots.pkl")
		row = compute_filtered_cloud_distance(
			snapshot_file,
			t0_df,
			day_code,
			speed_limit=speed_limit,
		)
		if row is None:
			continue
		rows.append(row)

	if not rows:
		return pd.DataFrame(
			columns=[
				"run_idx",
				"day_code",
				"day",
				"radius_m",
				"n_total",
				"n_selected",
				"speed_dsb_max_mps",
				"distance_centroid_m",
				"distance_mean_particle_m",
				"distance_variance_particle_m2",
			]
		)

	df = pd.DataFrame(rows).sort_values("radius_m").reset_index(drop=True)
	return df


def export_day_csv(df, output_dir, day_code):
	csv_path = os.path.join(output_dir, f"{day_code}_radius_distance.csv")
	df.to_csv(csv_path, index=False)
	print(f"Saved CSV: {csv_path}", flush=True)
	return csv_path


def plot_multi_epoch_radius_distance(
	day_frames,
	plot_path,
	speed_limit,
	metric_col="distance_centroid_m",
	variance_col=None,
):
	plt.figure(figsize=(8, 6))

	for color_idx, (day_code, df) in enumerate(day_frames.items()):
		plot_df = df[(df["radius_m"] > 0) & (df[metric_col] > 0)].copy()
		if variance_col is not None:
			plot_df = plot_df[plot_df[variance_col] >= 0].copy()
		if plot_df.empty:
			print(f"Skip plot for {day_code}: no valid filtered data.", flush=True)
			continue

		series_color = OKABE_ITO_COLORS[color_idx % len(OKABE_ITO_COLORS)]
		x_values_km = plot_df[metric_col] / 1e3
		if variance_col is not None:
			# Calculate standard deviation (sigma) from variance
			stddev_km = np.sqrt(plot_df[variance_col]) / 1e3
			plt.errorbar(
				x_values_km,
				plot_df["radius_m"],
				xerr=stddev_km,
				fmt="o-",
				ms=5,
				linewidth=2.0,
				elinewidth=1.0,
				color=series_color,
				ecolor=series_color,
				markerfacecolor=series_color,
				markeredgecolor="white",
				markeredgewidth=0.7,
				label=day_code,
				alpha=0.9,
				capsize=2.5,
			)
		else:
			plt.loglog(
				x_values_km,
				plot_df["radius_m"],
				marker="o",
				linestyle="-",
				ms=5,
				linewidth=2.0,
				color=series_color,
				markerfacecolor=series_color,
				markeredgecolor="white",
				markeredgewidth=0.7,
				label=day_code,
				alpha=0.9,
			)

	#plt.xlim(-20, 50)
	plt.xscale("log")
	plt.yscale("log")
	plt.xlabel("Distance to Didymos System Barycenter (km)")
	plt.ylabel("Particle Radius (m)")
	plt.title(rf"Size Sorting for Initial $v_{{DSB}} < {speed_limit}$ m/s")
	plt.grid(True, which="both", ls="--", linewidth=0.5, alpha=0.5)
	if plt.gca().has_data():
		plt.legend()
	plt.tight_layout()

	plt.savefig(plot_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
	plt.close()
	print(f"Saved plot: {plot_path}", flush=True)
	return plot_path


def build_arg_parser():
	parser = argparse.ArgumentParser(
		description="Plot size sorting: distance to DSB vs particle radius for multiple epochs."
	)
	parser.add_argument(
		"--day-codes",
		nargs="+",
		required=True,
		help="Epoch labels such as day_5.70 day_11.86 day_14.91",
	)
	parser.add_argument(
		"--data-root",
		required=True,
		help="Root directory containing per-epoch snapshot directories.",
	)
	parser.add_argument(
		"--dir-suffix",
		default="_bldrm",
		help="Suffix appended to each day_code to form the snapshot directory name.",
	)
	parser.add_argument(
		"--t0-file",
		required=True,
		help="Path to the T0 snapshot pickle file.",
	)
	parser.add_argument("--start", type=int, required=True, help="First run index.")
	parser.add_argument("--stop", type=int, required=True, help="Last run index, inclusive.")
	parser.add_argument("--step", type=int, default=1, help="Run index step.")
	parser.add_argument(
		"--output-dir",
		required=True,
		help="Directory for CSV outputs and the combined figure.",
	)
	parser.add_argument(
		"--plot-name",
		default=PLOT_NAME,
		help="Output image name.",
	)
	parser.add_argument(
		"--speed-limit",
		type=float,
		default=SPEED_DSB_MAX,
		help="Keep particles with T0 speed_dsb below this threshold (m/s).",
	)
	return parser


def main():
	args = build_arg_parser().parse_args()
	os.makedirs(args.output_dir, exist_ok=True)

	run_numbers = range(args.start, args.stop + 1, args.step)
	t0_df = get_t0_speed_dsb(args.t0_file)
	day_frames = {}

	for day_code in args.day_codes:
		data_dir = os.path.join(args.data_root, f"{day_code}{args.dir_suffix}")
		print(
			f"Processing {day_code}: runs {args.start}-{args.stop} step={args.step} from {data_dir}",
			flush=True,
		)
		df = process_day(day_code, data_dir, run_numbers, t0_df, speed_limit=args.speed_limit)
		export_day_csv(df, args.output_dir, day_code)
		day_frames[day_code] = df

	plot_path = os.path.join(args.output_dir, args.plot_name)
	plot_multi_epoch_radius_distance(
		day_frames,
		plot_path,
		args.speed_limit,
		"distance_centroid_m",
		"distance_variance_particle_m2",
	)


if __name__ == "__main__":
	main()
"""
	python plot_size_sorting_distance.py \
	--day-codes day_1.14 day_5.70 day_11.86 day_14.91 day_64.44 day_78.65 day_83.77 day_131.29 \
	--data-root /Users/linfel/didymos/data_high_shortterm_snapshot_data \
	--dir-suffix _bldrm \
	--t0-file /Users/linfel/didymos/data_high_shortterm_snapshot_data/day_0/001_snapshots.pkl \
	--start 1 --stop 50 \
	--output-dir /Users/linfel/didymos/shortterm_anal/size_sort \
	--plot-name distance_radius_multi_epoch_9.png \
	--speed-limit 0.2504
"""
