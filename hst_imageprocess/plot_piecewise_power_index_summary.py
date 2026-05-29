import glob
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def load_summary_tables(pattern):
	"""Load and combine all piecewise-fit summary tables."""
	paths = sorted(glob.glob(pattern))
	if not paths:
		raise FileNotFoundError(f"No summary files matched: {pattern}")

	frames = [pd.read_csv(path) for path in paths]
	return pd.concat(frames, ignore_index=True)


def build_segment_table(summary_df):
	"""Convert fit-line columns into one row per fitted segment."""
	segments = []
	for _, row in summary_df.iterrows():
		base = {
			"sub_dir": row["sub_dir"],
			"day_number": row["day_number"],
			"step_number": int(row["step_number"]),
		}

		segments.append(
			{
				**base,
				"piece": 1,
				"radius_start": row["fit1_start_radius"],
				"radius_end": row["fit1_end_radius"],
				"fit_slope": row["fit1_slope"],
				"fit_slope_error": row["fit1_slope_error"],
				"power_index": row["fit1_slope"] - 1.0,
			}
		)

		if pd.notna(row["fit2_slope"]):
			segments.append(
				{
					**base,
					"piece": 2,
					"radius_start": row["fit2_start_radius"],
					"radius_end": row["fit2_end_radius"],
					"fit_slope": row["fit2_slope"],
					"fit_slope_error": row["fit2_slope_error"],
					"power_index": row["fit2_slope"] - 1.0,
				}
			)

	segment_df = pd.DataFrame(segments)
	reliable = (
		segment_df["fit_slope"].notna()
		& segment_df["fit_slope_error"].notna()
		& (segment_df["fit_slope"] != 0)
		& (segment_df["fit_slope_error"].abs() <= 0.2 * segment_df["fit_slope"].abs())
	)
	return segment_df[reliable].copy()


def plot_piecewise_summary(segment_df, output_path):
	"""Plot piecewise slopes over radius range for all days and steps."""
	days = sorted(segment_df["day_number"].unique())
	steps = sorted(segment_df["step_number"].unique())
	markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
	colors = plt.cm.tab10(np.linspace(0, 0.8, max(len(days), 3)))[: len(days)]
	day_colors = {day: colors[idx] for idx, day in enumerate(days)}
	step_markers = {step: markers[idx % len(markers)] for idx, step in enumerate(steps)}

	plt.figure(figsize=(11, 7))

	for _, row in segment_df.iterrows():
		color = day_colors[row["day_number"]]
		marker = step_markers[row["step_number"]]
		linestyle = "-" if row["piece"] == 1 else "--"
		x0 = row["radius_start"]
		x1 = row["radius_end"]
		y = row["power_index"]
		xmid = np.sqrt(x0 * x1)

		plt.plot([x0, x1], [y, y], linestyle=linestyle, color=color, linewidth=2, alpha=0.85)
		plt.scatter(
			xmid,
			y,
			s=55,
			marker=marker,
			color=color,
			edgecolors="black",
			linewidths=0.6,
			zorder=3,
		)

	plt.xscale("log")
	plt.xlabel("Particle Radius (m)", fontsize=14)
	plt.ylabel(r"power index $\kappa$ of differential size distribution", fontsize=14)
	#plt.title("Piecewise Power Indices Across Days and Steps")
	plt.grid(True, which="both", ls="--", linewidth=0.5, alpha=0.7)
	ymin = min(segment_df["power_index"].min() - 0.2, -0.2)
	plt.ylim(ymin, 0.0)

	day_handles = [
		Line2D(
			[0],
			[0],
			color=day_colors[day],
			linewidth=2.5,
			label=rf"$T_0$+{day:.2f}",
		)
		for day in days
	]
	step_handles = [
		Line2D(
			[0],
			[0],
			marker=step_markers[step],
			color="white",
			markerfacecolor="0.55",
			markeredgecolor="black",
			markersize=8,
			label=f"Step {step}",
		)
		for step in steps
	]
	piece_handles = [
		Line2D([0], [0], color="0.3", linewidth=2, linestyle="-", label="Range 1"),
		Line2D([0], [0], color="0.3", linewidth=2, linestyle="--", label="Range 2"),
	]

	ax = plt.gca()
	legend_days = ax.legend(
		handles=day_handles,
		title="Day",
		loc="upper left",
		bbox_to_anchor=(0.01, 0.99),
		ncol=1,
		frameon=True,
	)
	ax.add_artist(legend_days)
	legend_steps = ax.legend(
		handles=step_handles,
		title="Step",
		loc="upper center",
		bbox_to_anchor=(0.20, 0.99),
		ncol=1,
		frameon=True,
	)
	ax.add_artist(legend_steps)
	ax.legend(
		handles=piece_handles,
		title="Radius Range",
		loc="upper right",
		bbox_to_anchor=(0.40, 0.99),
		ncol=1,
		frameon=True,
	)

	plt.tight_layout()
	plt.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.1)
	plt.close()


def main():
	workdir = "/Users/linfel/didymos/shortterm_anal/power_index_summary/NuclRm"
	pattern = os.path.join(workdir, "day_*_w_r_fit_summary.csv")
	output_path = os.path.join(workdir, "piecewise_power_index_summary_5.png")

	summary_df = load_summary_tables(pattern)
	segment_df = build_segment_table(summary_df)
	plot_piecewise_summary(segment_df, output_path)
	print(f"Plot saved as {output_path}")


if __name__ == "__main__":
	main()
