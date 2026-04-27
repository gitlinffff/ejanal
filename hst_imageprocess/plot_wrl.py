import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_w_r(radius, weights, errors, output_dir, segments=[slice(None)]):
	"""
	Plot fitted weights of different dust radius.
	Show error bar for each weight.
	"""

	plt.figure(figsize=(8, 6))
	colors = ['#8c564b', '#ff7f0e', '#2ca02c', '#9467bd']

	for i, ss in enumerate(segments):
		xp, yp = radius[ss], weights[ss]
		A = np.vstack([np.log10(xp), np.ones(len(xp))]).T
		b = np.log10(yp)
		x = np.linalg.lstsq(A, b, rcond=None)[0]

		fit_line = 10**x[1] * xp**x[0]
		plt.loglog(xp, fit_line, '--', color=colors[i % len(colors)], zorder=10,
		           label=f'Power Law Fit (slope={x[0]:.2f})')

	plt.errorbar(radius, weights,
				yerr=errors,
				fmt='bo',
				ms=4,
				capsize=3,
				alpha=0.4,
				label='Fitted Weights'
			)

	ymin = weights.min() * 0.1
	ymax = weights.max() * 10
	plt.ylim(ymin, ymax)

	plt.xlabel('Particle Radius (m)')
	plt.ylabel('Fitted Weights')
	plt.title('Weights vs. Radius')
	plt.legend(fontsize=13)
	plt.grid(True, which="both", ls="--", linewidth=0.5)
	plt.savefig(os.path.join(output_dir, "w_r.png"), dpi=150, bbox_inches='tight', pad_inches=0.1)
	plt.close()


def plot_w_rl(wdir):
	"""
	Plot fitted weights against dust sizes, seperated by different radial distance bins.
	"""
	
	filepath = os.path.join(wdir, "w_r.csv")
	if not os.path.exists(filepath):
				print(f"Error: {filepath} not found.")
				return

	# Load data
	df = pd.read_csv(filepath, dtype={"radial_group": int})

	# Plotting script logic
	plt.figure(figsize=(10, 6))

	# Grouping by 'radial_group'
	for name, group in df.groupby('radial_group'):
			# Sorting by radius ensures the line plots correctly
			group = group.sort_values('radius')
			
			# We plot radius vs weights with errors
			plt.errorbar(group['radius'], group['weights'], yerr=group['errors'], 
									 label=f'Radial Bin {int(name)}', fmt='-o', 
									 markersize=4, capsize=3, elinewidth=1, alpha=0.8)

	plt.xscale('log') # Useful if radius spans multiple orders
	plt.yscale('log') # Often weights/mass follow power laws
	plt.xlabel('Particle Radius [m]')
	plt.ylabel('Fitted Weight (Mass Scaling)')
	#plt.title('Fitted Weights vs Grain Size for different Radial Bins')
	plt.title('Fitted Weights vs Grain Size')
	plt.grid(True, which="both", ls="-", alpha=0.5)
	plt.legend(title='Distance from Dimorphos', bbox_to_anchor=(1.05, 1), loc='upper left')
	plt.tight_layout()

	plt.savefig(os.path.join(wdir, 'weights_distribution_plot.png'))
	print("Plot saved as weights_distribution_plot.png")
	plt.close()


def plot_w(wdir, segments=[slice(None)]):
	"""
	Plot from w_r.csv using either grouped or single-group logic.
	"""

	filepath = os.path.join(wdir, "w_r.csv")
	if not os.path.exists(filepath):
		print(f"Error: {filepath} not found.")
		return

	df = pd.read_csv(filepath)
	if 'radial_group' in df.columns:
		if df['radial_group'].nunique() > 1:
			plot_w_rl(wdir)
		else:
			plot_w_r(df['radius'].to_numpy(), df['weights'].to_numpy(),
			         df['errors'].to_numpy(), wdir, segments=segments)
			print("Plot saved as w_r.png")
	else:
		plot_w_r(df.['radius'].to_numpy(), df.['weights'].to_numpy(),
		         df.['errors'].to_numpy(), wdir, segments=segments)
		print("Plot saved as w_r.png")


if __name__ == "__main__":
	start = 260
	for step in [8, 4, 2, 1]:
		for stop in [380, 430, 480]:	
			wdir = f"/home/linfel/linfel_data/shortterm_anal/day_11.86_fabio_least_sq_optimize/day_11.86_{start}-{stop}_step{step}"
			plot_w(wdir)
