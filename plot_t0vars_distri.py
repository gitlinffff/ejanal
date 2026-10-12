# Plot the HST view of dusts with colorcoding of distance to Dimorphos and angle at T0

import os, pickle
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import pandas as pd

G = 6.6743e-11  # m^3 / kg s^2
M_SYSTEM = 5.5e11  # kg
MU = G * M_SYSTEM

def load_particle_data(filepath):
  """
  Loads particle data (ID, position) and radius from a pickled file.
  """
  try:
    with open(filepath, 'rb') as f:
      data = pickle.load(f)
      #p_t = data['p_t'][0]  # p_t is 2D array: [ID, x, y, z, vx, vy, vz]
      #radius_dust = data['radius_dust'] # radius_dust is the single radius value for this set
      #return p_t, radius_dust
      return data
  except FileNotFoundError:
    print(f"Error: File not found at {file_path}")
    return None

def get_r_sky_north():
	# matrix convert vector from 'Sun Body Center' to 'Didymos System Barycenter'
	SBC_rotate_DSB = np.array([[-0.703595792353257, -0.710438191316344, 0.015183454875444],
														[ 0.702824020343859, -0.692584740738747,  0.16237232930379 ],
														[-0.104839674791979,  0.124915784491013,  0.986612735258626]])

	# calculate sky north vector in 'Sun Body Center' and 
	# convert it to 'Didymos System Barycenter' frame
	obliq_earth = np.deg2rad(23.4392911)
	sky_north = np.array([0, np.sin(obliq_earth), np.cos(obliq_earth)])
	r_sky_north = SBC_rotate_DSB @ sky_north
	return r_sky_north

def get_T0_vars(filepath):
	"""
	Calculates dust particles' distance from Dimorphos and their ejection 
	angle relative to the cone axis (negative Y-axis) at T0.
	"""
	data = load_particle_data(filepath)
	p_t0 = data['p_t'][0]

	dimor = p_t0[1]
	dust  = p_t0[4:]
	ids = dust[:, 0].astype(np.int64)

	r_dust_dsb  = dust[:, 1:4]; v_dust_dsb  = dust[:, 4:7]
	r_dimor_dsb = dimor[1:4];   v_dimor_dsb = dimor[4:7]

	# Calculate dust position and velocity relative to Dimorphos
	r_dust_dimor = r_dust_dsb - r_dimor_dsb
	v_dust_dimor = v_dust_dsb - v_dimor_dsb

	# Distance and Velocity Magnitudes
	speed_dust_dsb = np.linalg.norm(v_dust_dsb, axis=1) # relative to DSB
	dist_dust_dimor = np.linalg.norm(r_dust_dimor, axis=1)
	speed_dust_dimor = np.linalg.norm(v_dust_dimor, axis=1)# relative to Dimorphos

	# Calculate Theta (Angle relative to -Y axis)
	cone_axis = np.array([0, -1, 0])
	cos_theta = (r_dust_dimor @ cone_axis) / dist_dust_dimor
	theta = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))

	# Eccentricity with respect to the DSB.
	dist_dust_dsb = np.linalg.norm(r_dust_dsb, axis=1)
	h_vec = np.cross(r_dust_dsb, v_dust_dsb)
	e_vec = np.cross(v_dust_dsb, h_vec) / MU - r_dust_dsb / dist_dust_dsb[:, np.newaxis]
	e = np.linalg.norm(e_vec, axis=1)

	# Osculating semimajor axis relative to DSB, treating the system as a point mass.
	# Positive for bound orbits, negative for unbound orbits, infinite at escape.
	v2_dust_dsb = np.sum(v_dust_dsb**2, axis=1)
	with np.errstate(divide='ignore'):
		a_dsb = 1.0 / (2.0 / dist_dust_dsb - v2_dust_dsb / MU)

	return {'dist_dust_dsb': dist_dust_dsb,
	        'dist_dust_dimor': dist_dust_dimor,
	        'speed_dust_dsb': speed_dust_dsb,
	        'speed_dust_dimor': speed_dust_dimor,
	        'theta': theta,
	        'e_dsb': e,
	        'a_dsb': a_dsb,
	        'ids': ids,
					}

def process_data(data_dir, RUN_NUMBERS, t0_vars, fraction=1.0):
	"""
	prepare for plotting, combine particle data from all datasets.
	"""
	r_sky_north = get_r_sky_north()

	t0_df = pd.DataFrame(t0_vars).set_index('ids')
	all_data = []
	for run_idx in RUN_NUMBERS:
		# Load the target dataset (e.g., Day 11)
		filepath = os.path.join(data_dir, f"{run_idx:03d}_snapshots.pkl")
		data = load_particle_data(filepath)
		if data is None:
			return

		particles = data['p_t'][0]
		dusts = particles[4:]
		#rdust = data['radius_dust']
		#day = data['day'][0]

		# randomly select a fraction of all dusts
		Nsample = int(len(dusts) * fraction)
		indices = np.sort(np.random.choice(len(dusts), size=Nsample, replace=False))
		sampled_dusts = dusts[indices, :]
		
		dust_ids = sampled_dusts[:, 0].astype(np.int64)

		# position vector
		r_earth = particles[3, 1:4]  # [x, y, z] of the Earth   (as a proxy of HST)
		r_dust = sampled_dusts[:, 1:4]  # [x, y, z] of all dust particles

		# =============== Project to HST view plane =======================
		# calculate the two basis vectors of the projection plane
		l1 = np.cross(r_sky_north, r_earth)
		l2 = np.cross(r_earth, l1)
		l1 = l1 / np.linalg.norm(l1)
		l2 = l2 / np.linalg.norm(l2)

		# create an array to record coordinates of particles projected onto the plane
		x_proj = r_dust @ l1    # x coordinate
		y_proj = r_dust @ l2    # y coordinate

		# Join on particle ID so projected positions and T0 values stay aligned.
		projected_df = pd.DataFrame({'ids': dust_ids, 'x': x_proj, 'y': y_proj}).set_index('ids')
		all_data.append(projected_df.join(t0_df, how='inner'))

	combined = pd.concat(all_data, ignore_index=True)
	return combined

def plot_t0vars_distribution(data_df, day_code, output_dir, sort=False):
	day = day_code.split('_')[1]
	alpha = 1
	lim = 5000e3

	# Use the aligned columns from process_data().
	all_x = data_df['x'].to_numpy()
	all_y = data_df['y'].to_numpy()
	all_dist = data_df['dist_dust_dimor'].to_numpy()
	all_dist_dsb = data_df['dist_dust_dsb'].to_numpy()
	all_v_d2dimor = data_df['speed_dust_dimor'].to_numpy()
	all_v_d2dsb = data_df['speed_dust_dsb'].to_numpy()
	all_theta = data_df['theta'].to_numpy()
	all_e_dsb = data_df['e_dsb'].to_numpy()
	all_a_dsb = data_df['a_dsb'].to_numpy()

#	for values, label, title, filename in (
#		(all_dist_dsb, 'Initial Distance from DSB [m]', 'Initial Distance from DSB', 'init_distance_dsb_2.png'),
#	):
#		print(f"Plot T0 {title.lower()}...", flush=True)
#		plt.figure(figsize=(8, 7))
#		sca = plt.scatter(all_x, all_y, c=values, s=0.5, cmap='viridis', alpha=alpha)
#		plt.colorbar(sca, label=label)
#		plt.xlim(-lim, lim)
#		plt.ylim(-lim, lim)
#		plt.xlabel('HST View Plane X [m]')
#		plt.ylabel('HST View Plane Y [m]')
#		plt.title(rf'{title} Distribution ($T_0$+{day}day HST FOV)')
#		plt.gca().set_aspect('equal', adjustable='box')
#		plt.savefig(os.path.join(output_dir, filename), dpi=300, bbox_inches='tight', pad_inches=0.1)
#		plt.close()

	if (1):
		print("Plot T0 Eccentricity relative to DSB...", flush=True)
		plt.figure(figsize=(8, 7))
		plot_x, plot_y, values = all_x, all_y, all_e_dsb
		if sort:
			# Sort descending (low values on top of image)
			sort_idx = np.argsort(all_e_dsb)[::-1]
			plot_x = all_x[sort_idx]
			plot_y = all_y[sort_idx]
			values = all_e_dsb[sort_idx]
		sca = plt.scatter(plot_x, plot_y, c=values,
											s=0.5, cmap='tab20', alpha=alpha,
											norm=colors.LogNorm(vmin=1e-1, vmax=1e2))
		plt.colorbar(sca, label='Initial Eccentricity relative to DSB')
		plt.xlim(-lim, lim)
		plt.ylim(-lim, lim)
		plt.xlabel('HST View Plane X [m]')
		plt.ylabel('HST View Plane Y [m]')
		plt.title(rf'Initial Eccentricity Distribution ($T_0$+{day}day HST FOV)')
		plt.gca().set_aspect('equal', adjustable='box')
		plt.savefig(os.path.join(output_dir, "init_e_dsb.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
		plt.close()

	if (1):
		print("Plot T0 semimajor axis relative to DSB...", flush=True)
		plt.figure(figsize=(8, 7))
		# Parabolic states have no finite semimajor axis to colorcode.
		finite = np.isfinite(all_a_dsb)
		plot_x, plot_y, values = all_x[finite], all_y[finite], all_a_dsb[finite]
		if sort:
			# Sort descending (low values on top of image)
			sort_idx = np.argsort(values)[::-1]
			plot_x = plot_x[sort_idx]
			plot_y = plot_y[sort_idx]
			values = values[sort_idx]
		a_lim = max(1e3, np.max(np.abs(values))) if values.size else 1e3
		sca = plt.scatter(plot_x, plot_y, c=values,
											s=0.5, cmap='tab20', alpha=alpha,
											norm=colors.SymLogNorm(linthresh=1e1, vmin=-1e5, vmax=1e2))
		plt.colorbar(sca, label='Initial Semimajor Axis relative to DSB [m]')
		plt.xlim(-lim, lim)
		plt.ylim(-lim, lim)
		plt.xlabel('HST View Plane X [m]')
		plt.ylabel('HST View Plane Y [m]')
		plt.title(rf'Initial Semimajor Axis Distribution ($T_0$+{day}day HST FOV)')
		plt.gca().set_aspect('equal', adjustable='box')
		plt.savefig(os.path.join(output_dir, "init_a_dsb.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
		plt.close()

	if (1):
		print("Plot T0 Distance from DSB...", flush=True)
		plt.figure(figsize=(8, 7))
		plot_x, plot_y, values = all_x, all_y, all_dist_dsb
		if sort:
			# Sort descending (low values on top of image)
			sort_idx = np.argsort(all_dist_dsb)[::-1]
			plot_x = all_x[sort_idx]
			plot_y = all_y[sort_idx]
			values = all_dist_dsb[sort_idx]
		sca = plt.scatter(plot_x, plot_y, c=values,
											s=0.5, cmap='tab20', alpha=alpha,
											norm=colors.LogNorm(vmin=1e3, vmax=1.5e3))
		plt.colorbar(sca, label='Iniitial Distance from DSB [m]')
		plt.xlim(-lim, lim)
		plt.ylim(-lim, lim)
		plt.xlabel('HST View Plane X [m]')
		plt.ylabel('HST View Plane Y [m]')
		plt.title(rf'Initial Distance from DSB ($T_0$+{day}day HST FOV)')
		plt.gca().set_aspect('equal', adjustable='box')
		plt.savefig(os.path.join(output_dir, "init_distance_dsb.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
		plt.close()


	if (1):
		print("Plot T0 Distance from Dimorphos...", flush=True)
		plt.figure(figsize=(8, 7))
		plot_x, plot_y, values = all_x, all_y, all_dist
		if sort:
			# Sort descending (low values on top of image)
			sort_idx = np.argsort(all_dist)[::-1]
			plot_x = all_x[sort_idx]
			plot_y = all_y[sort_idx]
			values = all_dist[sort_idx]
		sca = plt.scatter(plot_x, plot_y, c=values,
											s=0.5, cmap='tab20', alpha=alpha,
											norm=colors.LogNorm(vmin=50, vmax=1e3))
		plt.colorbar(sca, label='Iniitial Distance from Dimorphos [m]')
		plt.xlim(-lim, lim)
		plt.ylim(-lim, lim)
		plt.xlabel('HST View Plane X [m]')
		plt.ylabel('HST View Plane Y [m]')
		plt.title(rf'Initial Distance from Dimorphos ($T_0$+{day}day HST FOV)')
		plt.gca().set_aspect('equal', adjustable='box')
		plt.savefig(os.path.join(output_dir, "init_distance_dimor.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
		plt.close()

	if (1):
		print("Plot T0 speed relative to Dimorphos...", flush=True)
		plt.figure(figsize=(8, 7))
		plot_x, plot_y, plot_speed = all_x, all_y, all_v_d2dimor
		if sort:
			# Sort descending (low speed on top of image)
			sort_idx = np.argsort(all_v_d2dimor)[::-1]
			plot_x = all_x[sort_idx]
			plot_y = all_y[sort_idx]
			plot_speed = all_v_d2dimor[sort_idx]
		sca = plt.scatter(plot_x, plot_y, c=plot_speed,
											s=0.5, cmap='tab20', alpha=alpha,
											norm=colors.LogNorm(vmin=0.07, vmax=0.5))
		plt.colorbar(sca, label='Initial speed relative to Dimorphos [m/s]')
		plt.xlim(-lim, lim)
		plt.ylim(-lim, lim)
		plt.xlabel('HST View Plane X [m]')
		plt.ylabel('HST View Plane Y [m]')
		plt.title(rf'Initial speed Distribution ($T_0$+{day}day HST FOV)')
		plt.gca().set_aspect('equal', adjustable='box')
		plt.savefig(os.path.join(output_dir, "init_v_d2dimor.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
		plt.close()

	if (1):
		print("Plot T0 speed relative to DSB...", flush=True)
		plt.figure(figsize=(8, 7))
		plot_x, plot_y, plot_speed = all_x, all_y, all_v_d2dsb
		if sort:
			# Sort descending (low speed on top of image)
			sort_idx = np.argsort(all_v_d2dsb)[::-1]
			plot_x = all_x[sort_idx]
			plot_y = all_y[sort_idx]
			plot_speed = all_v_d2dsb[sort_idx]
		sca = plt.scatter(plot_x, plot_y, c=plot_speed,
											s=0.5, cmap='tab20', alpha=alpha,
											norm=colors.LogNorm(vmin=0.18, vmax=0.8))
		plt.colorbar(sca, label='Initial speed relative to DSB [m/s]')
		plt.xlim(-lim, lim)
		plt.ylim(-lim, lim)
		plt.xlabel('HST View Plane X [m]')
		plt.ylabel('HST View Plane Y [m]')
		plt.title(rf'Initial speed Distribution ($T_0$+{day}day HST FOV)')
		plt.gca().set_aspect('equal', adjustable='box')
		plt.savefig(os.path.join(output_dir, "init_v_d2dsb.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
		plt.close()

	if (1):
		print("Plot T0 angle within the position cone...", flush=True)
		plt.figure(figsize=(8, 7))
		plot_x, plot_y, values = all_x, all_y, all_theta
		if sort:
			# Sort descending (low values on top of image)
			sort_idx = np.argsort(all_theta)[::-1]
			plot_x = all_x[sort_idx]
			plot_y = all_y[sort_idx]
			values = all_theta[sort_idx]
		sca = plt.scatter(plot_x, plot_y, c=values,
											s=0.5, cmap='tab20', alpha=alpha,
											norm=colors.LogNorm(vmin=1, vmax=90))
		plt.colorbar(sca, label='Initial Angle in the Position Cone [degree]')
		plt.xlim(-lim, lim)
		plt.ylim(-lim, lim)
		plt.xlabel('HST View Plane X [m]')
		plt.ylabel('HST View Plane Y [m]')
		plt.title(rf'Initial Angle in the Position Cone ($T_0$+{day}day HST FOV)')
		plt.gca().set_aspect('equal', adjustable='box')
		plt.savefig(os.path.join(output_dir, "init_angle.png"), dpi=300, bbox_inches='tight', pad_inches=0.1)
		plt.close()

	print(f"Images saved to {output_dir}")

if __name__ == "__main__":
	day_code = "day_64.44"
	DATA_DIR = f"/Users/linfel/didymos/data_high_longterm_snapshot_data/{day_code}"
	RUN_NUMBERS = range(35, 50, 1)
	T0_DATA_PATH = "/Users/linfel/didymos/data_high_shortterm_snapshot_data/day_0/001_snapshots.pkl"
	OUTPUT_DIR = f"/Users/linfel/didymos/longterm_anal/t0var_HST_FOV/{day_code}"
	PLOT_FRAC = 0.005
	os.makedirs(OUTPUT_DIR, exist_ok=True)

	# get all particles' ID, distance, and theta from T0 snapshot 
	t0_vars = get_T0_vars(T0_DATA_PATH)
	# associate particle's coordinates on view plane with their initial distance and theta
	all_data = process_data(DATA_DIR, RUN_NUMBERS, t0_vars, PLOT_FRAC)
	# create the plot
	plot_t0vars_distribution(all_data, day_code, OUTPUT_DIR, True)
