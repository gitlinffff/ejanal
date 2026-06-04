"""
Use .pkl data
Plot HST view of particles in several datasets
"""

import numpy as np
import os, pickle
import matplotlib.pyplot as plt
import colorsys
from datetime import datetime, timedelta
from frame_renderer import init_worker, render_single_HSTview_colorgroups

def color_palette(num):
	if num > 60:
		# The 'hsv' colormap provides colors based on the full color wheel (360 degrees)
		cmap = plt.cm.get_cmap('hsv', num)
		cp = [cmap(i)[:3] for i in range(num)]
	else:
		cp = list(plt.cm.tab20.colors) + list(plt.cm.tab20b.colors) + list(plt.cm.tab20c.colors) 
		cp = [c[:3] for c in cp[:num]]
	return cp

def color_palette_distinguish(num):
  """
  Generate a color palette where neighboring indices are visually distinguishable.

  Returns
  -------
  cp : list of tuple
      List of RGB colors, each as (r, g, b), values in [0, 1].
  """

  if num <= 0:
    return []

  # Good qualitative Matplotlib palettes
  base = (
    list(plt.cm.tab20.colors)
    + list(plt.cm.tab20b.colors)
    + list(plt.cm.tab20c.colors)
  )

  if num <= len(base):
    # Reorder the 60 tab colors so neighbors are less similar
    order = [
      0, 20, 40, 1, 21, 41, 2, 22, 42, 3, 23, 43,
      4, 24, 44, 5, 25, 45, 6, 26, 46, 7, 27, 47,
      8, 28, 48, 9, 29, 49, 10, 30, 50, 11, 31, 51,
      12, 32, 52, 13, 33, 53, 14, 34, 54, 15, 35, 55,
      16, 36, 56, 17, 37, 57, 18, 38, 58, 19, 39, 59,
    ]
    return [base[i][:3] for i in order[:num]]

  # For many colors: use golden-ratio hue jumps.
  # This avoids neighboring colors being adjacent on the hue wheel.
  golden_ratio = 0.618033988749895

  cp = []
  h = 0.0

  for i in range(num):
    h = (h + golden_ratio) % 1.0

    # Cycle saturation/value to improve contrast beyond hue alone
    s = [0.90, 0.65, 0.80][i % 3]
    v = [0.95, 0.75, 0.55][(i // 3) % 3]

    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    cp.append((r, g, b))

  return cp

def color_palette_20(num):
  """
  Return up to 20 visually distinguishable RGB colors.
  """

  palette = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
    "#bcbd22",  # olive
    "#17becf",  # cyan

    "#aec7e8",  # light blue
    "#ffbb78",  # light orange
    "#98df8a",  # light green
    "#ff9896",  # light red
    "#c5b0d5",  # light purple
    "#c49c94",  # light brown
    "#f7b6d2",  # light pink
    "#c7c7c7",  # light gray
    "#dbdb8d",  # light olive
    "#9edae5",  # light cyan
  ]

  if num > len(palette):
    raise ValueError(f"This palette supports at most {len(palette)} colors.")

  return [tuple(int(c[i:i+2], 16) / 255 for i in (1, 3, 5)) for c in palette[:num]]

def plot_HSTview_colorgroups(filenames, output_dir, day, axis_lims):
	"""
	HST view: color groups of particles in different sizes
	"""
	# Set parameters
	N_datasets = len(filenames)
	sid = 4  # starting index of dusts (0-3 are Didymos, Dimorphos, Sun, Earth)

	# Use a colormap to get distinct colors
	colors = color_palette_20(N_datasets)

	# print datetime
	start_time = datetime.strptime("2022-09-26 23:17:04.1830", "%Y-%m-%d %H:%M:%S.%f")
	new_time = start_time + timedelta(days=day)
	print(f"Plotting T0+{day} day, {new_time}")
	target_seconds = day * 86400.

	# combine datasets of all sizes
	p_allsize = []
	group_labels = {}

	for i in range(N_datasets):
			# Read particle data
			with open(filenames[i], 'rb') as f:
					data = pickle.load(f)
					p_t = data['p_t'][0]
					radius_dust = data['radius_dust']
					day = data['day'][0]
					print(f"Using data **{filenames[i].split('/')[-1]}**, day={day}, radius={radius_dust}")

			# set group label
			group_labels[i+1] = [f"{radius_dust:.2e}", '#{:02x}{:02x}{:02x}'.format(
					int(colors[i][0] * 255),
					int(colors[i][1] * 255),
					int(colors[i][2] * 255))]

			# add a new column denoting the group of particles
			new_col = np.full((p_t.shape[0], 1), i+1)
			new_col[:sid] = 0  # Didymos, Dimorphos, Sun, Earth should not be grouped with other particles
			p_t = np.hstack((p_t, new_col))

			# add Didymos, Dimorphos, Sun, Earth to the beginning of the list
			if i==0:  #either average the position of sun and earth across datasets, or interpolate position of dusts to a certain moment
					p_allsize.append(p_t[:sid])

			# randomly select dusts based on weight percentage and add dust data to the list
			size_weight = 1 / N_datasets  # custom weight
			num_select = int(size_weight * (len(p_t) - sid))
			selected_indices = np.random.choice(range(sid,len(p_t)), num_select, replace=False)
			p_allsize.append(p_t[selected_indices])

	p_allsize = np.vstack(p_allsize)

	# pass global variables
	init_worker(data_p=[p_allsize], time=np.array([target_seconds]), axis_lim_list=axis_lims, output_dir=output_dir, group_labels=group_labels)
	# render the image
	alpha = 0.05 # transparency of the plotted points
	render_single_HSTview_colorgroups(0, alpha=alpha)


def main_plot():
	day_code = "day_64.44"  # set the day label
	RUN_NUMBERS = range(38, 46) # select datasets
	
	# .pkl snapshots data path
	data_dir = (f"/home/linfel/linfel_data/data_high_longterm_snapshot_data/"
							f"{day_code}")
	filenames = [os.path.join(data_dir, f"{i:03d}_snapshots.pkl") for i in RUN_NUMBERS]

	# Ensure output directory exists for saving frames
	output_dir = f"/home/linfel/linfel_data/longterm_anal/{day_code}"
	os.makedirs(output_dir, exist_ok=True)

	axis_lims = [-4500e3, 4500e3, -4500e3, 4500e3]    # m
	#axis_lims = [-28799e3, 28799e3, -28799e3, 28799e3]    # m

	day = float(day_code.split('_')[1])
	plot_HSTview_colorgroups(filenames, output_dir, day, axis_lims)

def multi_plots():
	day_code = "day_131.29"  # set the day label
	RUN_RANGES = [
	      #(25, 42),  # Runs 25 through 41
	      (34, 51), (35, 51), (36, 51)
				]
	
	for start_num, stop_num in RUN_RANGES:
		# data path
		data_dir = f"/Users/linfel/didymos/data_high_longterm_snapshot_data/{day_code}"
		filenames = [os.path.join(data_dir, f"{i:03d}_snapshots.pkl") for i in range(start_num, stop_num)]

		# Ensure output directory exists for saving frames
		output_dir = (f"/Users/linfel/didymos/longterm_anal/{day_code}/"
									f"{start_num}-{stop_num-1}_sizesorting")
		os.makedirs(output_dir, exist_ok=True)

		axis_lims = [-10000e3, 25000e3, -20000e3, 20000e3]    # m

		day = float(day_code.split('_')[1])
		plot_HSTview_colorgroups(filenames, output_dir, day, axis_lims)

if __name__ == "__main__":
	multi_plots()
	#main_plot()
