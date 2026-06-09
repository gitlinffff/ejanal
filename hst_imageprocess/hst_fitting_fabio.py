# Fit HST image using Fabio's method for scattering calculation.

import time
import os, pickle
import h5py
from astropy.io import fits
import numpy as np
from scipy.optimize import least_squares
import miepython as mie
import matplotlib.pyplot as plt
from coordinates import position_dict, day_hstfile_mapping
from render_synthetic import plot_fitted_image
from divide_ejectacone import map_radial_particle_groups

def process_hst(hst_file, day_code, output_dir):
	# Load FITS image
	with fits.open(hst_file) as hdul:
			hst_data = hdul[0].data  # assuming image is in HDU 0
			header = hdul[0].header

	# Show metadata
	orientat = header.get('ORIENTAT', 'N/A')
	utc_mid = header.get('UTC-MID', 'N/A')
	print(f"HST image metadata:\n orientation: {orientat}\n time: {utc_mid}", flush=True)

	# clean data
	hst_data[(hst_data < 0.0) | ~np.isfinite(hst_data)] = np.nan

	# Calculate target distance
	r_Didy_sys_bary = position_dict['Didy_sys_bary'][day_code] # Sun Body Center frame
	r_Hubble = position_dict['Hubble'][day_code]
	target_distance = np.linalg.norm(r_Didy_sys_bary - r_Hubble)  # km

	# Hubble pixel size
	pixel_arcsec = 0.04
	range_km = target_distance
	pixel_fov = np.deg2rad(pixel_arcsec / 3600)  # pixel field of view in rad
	pixel_km = 2 * range_km * np.tan(pixel_fov/2)

	# Axes in km
	ny, nx = hst_data.shape
	x_km = np.arange(nx+1) * pixel_km
	y_km = np.arange(ny+1) * pixel_km
	x_km = x_km - x_km[-1]/2
	y_km = y_km - y_km[-1]/2
	X, Y = np.meshgrid(x_km, y_km)   # km

	# Plot HST observation
	data = hst_data.copy()
	data[~np.isfinite(data)] = 0.0
	log10data = np.log10(data + 1e-20)

	plt.figure(figsize=(8, 8))
	pc = plt.pcolormesh(X, Y, log10data, cmap='cividis', shading='auto', vmin=-8, vmax=-2)#np.nanmax(log10data))
	plt.xlabel('X Distance (km)')
	plt.ylabel('Y Distance (km)')
	plt.title(f'HST on {utc_mid}  {nx}*{ny} pixel: {pixel_km:.1f}km')
	plt.grid(True, linestyle='--', linewidth=0.1, color='red', alpha=0.7)
	plt.gca().set_aspect('equal', adjustable='box')

	cbar = plt.colorbar(pc, orientation='horizontal', pad=0.07, shrink=0.6, aspect=30)  # pad adjusts spacing
	cbar.set_label(r'$\log_{10}$(Brightness) [$W m^{-2} \mu m^{-1} sr^{-1}$]')

	plt.tight_layout()
	plt.savefig(os.path.join(output_dir, f'hst_{day_code}.png'), dpi=300, bbox_inches='tight', pad_inches=0.1)
	#plt.show()
	plt.close()

	return hst_data, x_km, y_km, pixel_km

def estimate_background_floor(hst_data, roi_flat=None, clip_sigma=3.0, floor_sigma=3.0):
	data = np.asarray(hst_data, dtype=float)

	if roi_flat is not None and roi_flat.shape == data.reshape(-1).shape:
		# Use pixels outside the fitted tail region.
		sample = data.reshape(-1)[~roi_flat]
	else:
		sample = data.reshape(-1)

	sample = sample[np.isfinite(sample)]
	if sample.size == 0:
		raise ValueError("No finite pixels available for background estimate.")

	background_level = float(np.median(sample))
	mad = float(np.median(np.abs(sample - background_level)))
	robust_sigma = 1.4826 * mad

	if robust_sigma > 0:
		keep = np.abs(sample - background_level) <= clip_sigma * robust_sigma
		clipped = sample[keep]
		if clipped.size > 0:
			background_level = float(np.median(clipped))
			mad = float(np.median(np.abs(clipped - background_level)))
			robust_sigma = 1.4826 * mad

	# For log fitting, the floor should be a positive noise amplitude.
	positive = data[np.isfinite(data) & (data > 0)]
	tiny_positive = np.percentile(positive, 1) if positive.size else 1e-20

	I_floor = max(floor_sigma * robust_sigma, tiny_positive, 1e-20)
	return background_level, robust_sigma, I_floor

def process_simu_intensity(simu_data_dir, RUN_NUMBERS, x_km, y_km, ids_by_bin):
	# Parameters
	m = 1.7 - 0.01j       # refractive index of particle
	lambda0 = 555.6e-9    # wavelength in vacuum (m)
	au = 1.495978707e11   # m
	pixel_arcsec = 0.04   # HST pixel size
	pixel_fov = np.deg2rad(pixel_arcsec / 3600)  # pixel field of view in rad
	
	# matrix convert vector from 'Sun Body Center' to 'Didymos System Barycenter'
	SBC_rotate_DSB = np.array([[-0.703595792353257, -0.710438191316344, 0.015183454875444],
														[ 0.702824020343859, -0.692584740738747,  0.16237232930379 ],
														[-0.104839674791979,  0.124915784491013,  0.986612735258626]])

	# calculate sky north vector in 'Sun Body Center' and 
	# convert it to 'Didymos System Barycenter' frame
	obliq_earth = np.deg2rad(23.4392911)
	sky_north = np.array([0, np.sin(obliq_earth), np.cos(obliq_earth)])
	r_sky_north = SBC_rotate_DSB @ sky_north

	# Bins of the image
	xedges = x_km * 1e3
	yedges = y_km * 1e3

	irrad_maps = []
	d_away = [] # store distance of cloud of particles to DSB
	rlist = []
	Np_list = []
	blist = []

	# process every dataset
	for run_idx in RUN_NUMBERS:
		file = os.path.join(simu_data_dir, f"{run_idx:03d}_snapshots.pkl")
		# Read particle data
		with open(file, 'rb') as f:
			data = pickle.load(f)
			p_t = data['p_t'][0]
			radius_dust = data['radius_dust']
			Np = data['Np'][0]
			day = data['day'][0]
			print(f"using data {file}  day={day}")

		# position vector
		r_earth = p_t[3, 1:4]  # [x, y, z] of the Earth   (as a proxy of HST)
		r_dust = p_t[4:, 1:4]  # [x, y, z] of all dust particles
		r_sun = p_t[2, 1:4]    # [x, y, z] of the Sun

		# =============== particle magnitude =======================
		# vectors and norms
		r_dust2earth = r_earth - r_dust
		r_dust2sun = r_sun - r_dust
		d_PC = np.linalg.norm(r_dust2earth, axis=1)
		d_PS = np.linalg.norm(r_dust2sun, axis=1)

		# Particle single scattering albedo
		#size_para = 2 * np.pi * radius_dust / lambda0
		#qext, qsca, qback, g = mie.efficiencies_mx(m, size_para)
		#omega = qsca/qext
		omega = 0.15 # use constant particle albedo

		# phase angle
		cos_alpha = np.einsum('ij,ij->i', r_dust2sun, r_dust2earth) / (d_PC * d_PS) # cos phase angle
		alpha = np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0))) # phase angle (degree)

		# magnitude at 1AU from Sun and observer with 0 phase angle
		m_10 = 5 * np.log10(1329/(2e-3 * radius_dust * np.sqrt(omega)))

		# particle visual magnitude
		vm = m_10 + 5 * np.log10(d_PC*d_PS/au**2) + 0.013*alpha

		# radiometric flux
		E_vega = 3.44e-8  # Vega reference irradiance in visible W m-2 um-1
		E_radio = E_vega * 10 ** ((0.03 - vm)/2.5)  # W m-2 um-1

		# =============== Project to HST view plane =======================
		# calculate the two basis vectors of the projection plane
		l1 = np.cross(r_sky_north, r_earth)
		l2 = np.cross(r_earth, l1)
		l1 = l1 / np.linalg.norm(l1)
		l2 = l2 / np.linalg.norm(l2)

		# create an array to record coordinates of particles projected onto the plane
		x_proj = np.dot(r_dust, l1)    # x coordinate
		y_proj = np.dot(r_dust, l2)    # y coordinate

		# ===== Loop over each radial binned group to create 2D irradiance map ====
		for bin_num, stored_ids in sorted(ids_by_bin.items()):
			bin_mask = np.isin(p_t[4:, 0].astype(np.int64), stored_ids)
			x_bin_dust = x_proj[bin_mask]; y_bin_dust = y_proj[bin_mask]
			E_bin_radio = E_radio[bin_mask]

			# 2D irradiance map on the projected view plane
			irrad_map, _, _ = np.histogram2d(  # irradiance of each pixel (W m-2 um-1)
				x_bin_dust,        # x coordinate
				y_bin_dust,        # y coordinate
				bins=[xedges, yedges],
				weights=E_bin_radio,
				density=False  # Set True if you want normalized density
			)
			irrad_map = irrad_map.T

			# Consider solid angle of pixel to align the unit as HST data
			# and consider WFC3 F350LP filter
			E_filter = 2.7554e-8  # W m-2 um-1
			irrad_map *= (E_filter/E_vega / pixel_fov**2) # W m-2 um-1 sr-1
			
			irrad_maps.append(irrad_map)
			rlist.append(radius_dust)
			Np_list.append(len(x_bin_dust))
			blist.append(bin_num)

		# ================== Distance of cloud of dust to DSB ====================
		dust_bary = np.mean(r_dust, axis=0)  # average position of the dust particles
		distance_to_DSB = np.linalg.norm(dust_bary)

		# record the results
		d_away.append(distance_to_DSB)

	sim_stack = np.stack(irrad_maps, axis=-1)  # shape: (ny, nx, n_sizes)
	
	return sim_stack, np.array(rlist), np.array(d_away), np.array(Np_list), np.array(blist)

def residuals_logSpace(weights, I_models, I_obs, I_floor):
	I_fit = I_models @ weights
	log_obs = np.log10(I_obs + I_floor)
	log_fit = np.log10(I_fit + I_floor)
	return (log_obs - log_fit)

def fit_weight(simu, obsr, roi_flat):
	# set fitting input X and Y
	N_basis = np.shape(simu)[-1]
	fit_input_X = simu.reshape(-1, N_basis)  # shape: (ny*nx, N_basis)
	fit_input_Y = obsr.flatten()             # shape: (ny*nx)

	# Get the background level of the observation data
	background_level, sigma_bg, I_floor = estimate_background_floor(fit_input_Y, roi_flat)
	print(f"\n{'background_level':>20} {'sigma_bg':>20} {'I_floor':>20}\n"
			  f"{background_level:>20.2e} {sigma_bg:>20.2e} {I_floor:>20.2e}\n",
				flush=True)

	# Create finite value mask
	finite_mask = np.isfinite(fit_input_Y)

	if roi_flat.shape != finite_mask.shape:
		print("Error: roi_flat.shape mismatch. Using only finite_mask.")
		combined_mask = finite_mask
	else:
		combined_mask = finite_mask & roi_flat

	# Filter the input data using the mask
	fit_input_X_filtered = fit_input_X[combined_mask, :]
	fit_input_Y_filtered = fit_input_Y[combined_mask]

	# --- min/max values ---
	sim_min = np.min(fit_input_X_filtered)
	sim_max = np.max(fit_input_X_filtered)
	hst_min = np.min(fit_input_Y_filtered)
	hst_max = np.max(fit_input_Y_filtered)
	# --- Formatted Print Statement ---
	# The f-string formatting aligns the text and numbers into clean columns.
	# :<20 means left-align in a 20-character space.
	# :>15.2e means right-align in a 15-character space, formatted in scientific notation with 2 decimals.
	print(f"{'Pixels to fit':<20} {'min':>15} {'max':>15} \n",
	      f"{'-'*55} \n", # Optional: adds a separator line for clarity
	      f"{'Simulation':<20} {sim_min:>15.2e} {sim_max:>15.2e} \n",
	      f"{'HST Observation':<20} {hst_min:>15.2e} {hst_max:>15.2e}", flush=True)

	# set initial weights
	initial_weights = np.ones(N_basis)
#	initial_weights = np.array([1.48607575e-01, 2.03574515e-01, 3.44638220e-01, 4.84672084e-01,
#															5.36902768e-01, 5.75193493e-01, 6.08559074e-01, 5.99757568e-01,
#															5.61236310e-01, 4.91978292e-01, 3.86263984e-01, 2.45922593e-01,
#															7.13588707e-09, 7.13588707e-09])

	# Define bounds: All weights must be between 0 and infinity
	lower_bounds = np.zeros(N_basis)
	upper_bounds = np.ones(N_basis) * np.inf # Or a physical upper limit

	# least square fitting
	result = least_squares(
		residuals_logSpace,
		initial_weights,
		bounds=(lower_bounds, upper_bounds),
		args=(fit_input_X_filtered, fit_input_Y_filtered, I_floor),
		verbose=1 # Helpful to see the convergence path
	)
	final_weights = result.x

	# --- CALCULATE ERROR BARS (UNCERTAINTIES) ---
	J = result.jac  # Jacobian
	r = result.fun  # residuals

	active_tol = 1e-12
	free_mask = final_weights > active_tol
	n_free = np.count_nonzero(free_mask)
	m = fit_input_Y_filtered.size
	dof = m - n_free

	weight_errors = np.full_like(final_weights, np.nan)

	if n_free > 0 and dof > 0:
		J_free = J[:, free_mask]

		chi2 = np.sum(r**2)
		reduced_chi2 = chi2 / dof

		# Conservative scaling. If sigma_log is perfect, reduced_chi2 should be near 1.
		scale = max(reduced_chi2, 1.0)

		C_free = scale * np.linalg.pinv(J_free.T @ J_free)
		weight_errors[free_mask] = np.sqrt(np.diag(C_free))

		print(f"weighted log chi2={chi2:.4e}, dof={dof}, reduced_chi2={reduced_chi2:.4e}", flush=True)
	else:
		print("Warning: Cannot estimate covariance; no free weights or non-positive dof.", flush=True)

#	# 1. Extract the Jacobian (J) and the residuals (r)
#	J = result.jac
#	r = result.fun
#
#	# 2. Define m (data points) and n (parameters)
#	m = fit_input_Y_filtered.size
#	n = initial_weights.size
#
#	# Degrees of freedom
#	dof = m - n
#
#	# 3. Calculate the estimated variance of the residuals (sigma_r^2)
#	r_variance = np.sum(r**2) / dof
#
#	# 4. Calculate the approximated Covariance Matrix (C)
#	try:
#		J_T_J_inv = np.linalg.pinv(J.T @ J)
#		C = r_variance * J_T_J_inv
#		weight_errors = np.sqrt(np.diag(C))    
#	except np.linalg.LinAlgError:
#		# Handle case where the matrix is singular (no unique inverse)
#		print("Warning: Cannot calculate covariance matrix. J^T J is singular.", flush=True)
#		weight_errors = np.full_like(final_weights, np.nan)

	# Calculate final results
	I_fit = (fit_input_X @ final_weights).reshape(np.shape(simu)[:2])

	return final_weights, weight_errors, I_fit

def fitting_scatterplot(I_fit, obsr, output_dir, roi_flat=None):
	x_data, y_data = I_fit.flatten(), obsr.flatten()
	if roi_flat is not None:
		mask = np.isfinite(y_data) & roi_flat
	else:
		mask = np.isfinite(y_data)

	x_data_filtered, y_data_filtered = x_data[mask], y_data[mask]
	log10x = np.log10(x_data_filtered + 1e-20)
	log10y = np.log10(y_data_filtered + 1e-20)

	# Find the combined min and max for both axes
	min_val = min(np.min(log10x), np.min(log10y))
	max_val = max(np.max(log10x), np.max(log10y))

	# Add a little padding to the range
	padding = (max_val - min_val) * 0.05
	axis_min = min_val - padding
	axis_max = max_val + padding
	axis_limits = [axis_min, axis_max]

	bin_edges = np.linspace(axis_min, axis_max, 251)

	# create 2D histogram for performance of model fit
	_den, _, _ = np.histogram2d( # particle density of each pixel
			log10x,        # x coordinate
			log10y,        # y coordinate
			bins=[bin_edges, bin_edges],
			density=False  # Set True if you want normalized density
	)
	_den = _den.T

	X, Y = np.meshgrid(bin_edges, bin_edges)

	plt.figure(figsize=(8, 8))
	pc = plt.pcolormesh(X, Y, _den, cmap='cividis', shading='auto')

	# Draw the y=x reference line
	plt.plot(axis_limits, axis_limits, 'r--', label='y=x') # 'r--' is a red dashed line

	# colar bar
	cbar = plt.colorbar(pc, orientation='horizontal', pad=0.1, shrink=0.5, aspect=30)
	cbar.set_label(r'Number of Points per Bin')

	plt.gca().set_aspect('equal', adjustable='box')
	plt.xlim(axis_limits)
	plt.ylim(axis_limits)

	plt.xlabel("Predicted Intensity (log10)")
	plt.ylabel("Observed Intensity (log10)")
	plt.title("Model Fit vs. Observation (Density Plot)")
	plt.legend(loc="lower right")
	plt.grid(True, linestyle='--', alpha=0.3)

	plt.savefig(os.path.join(output_dir,'modelfit_scatterplot_.png'), dpi=300, bbox_inches='tight')
	#plt.show()
	plt.close()

def plot_w_r(radius, weights, errors, output_dir, segments=[slice(None)]):
	"""
	plot fitted weights of different dust radius.
	Show error bar for each weight.
	"""

	plt.figure(figsize=(8, 6))
	
	# Define a list of distinguishable colors
	colors = ['#8c564b', '#ff7f0e', '#2ca02c', '#9467bd']
	
	# piece wise fit and plot fit line
	for i,ss in enumerate(segments):
		xp, yp = radius[ss], weights[ss]
		# calculate the power using a linear regression (A@x=b)
		# assume a power model between weights and radius
		A = np.vstack([np.log10(xp), np.ones(len(xp))]).T
		b = np.log10(yp)
		x = np.linalg.lstsq(A, b, rcond=None)[0] # slope and intercept

		# Plot the linear fit line
		fit_line = 10**x[1] * xp**x[0]
		plt.loglog(xp, fit_line, '--', color=colors[i%len(colors)], zorder=10, 
		           #label=f'Power Law Fit (slope={x[0]:.2f} intercept={x[1]:.2f})')
		           label=f'Power Law Fit (slope={x[0]:.2f})')

	# plot the weights
	#plt.loglog(radius, weights, 'bo')
	
	# plot the error bar for weights	
	plt.errorbar(radius, weights, 
							 yerr=errors,
				fmt='bo',    # Blue circles for data points
				#linestyle='-', # Connect the points with a line
				ms=4,
				capsize=3,     # Length of the error bar caps
				alpha=0.4,
				label=f'Fitted Weights'
			)

	# axis settings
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

# ==================== h5 save and load file ========================
def save_array_to_h5(file_path, data_name, data):
	start_time = time.time()
	# 'w' means open the file for writing (creates it if it doesn't exist)
	with h5py.File(file_path, 'w') as f:
		dset = f.create_dataset(
			data_name, 
			data=data, 
			compression='gzip', 
			compression_opts=4  # sets the compression level (1 is fastest, 9 is highest ratio
		)
	end_time = time.time()
	print(f"{file_path} Save successful in {end_time - start_time:.4f} seconds.", flush=True)

def load_array_from_h5(file_path, data_name):
	start_time = time.time()
	# 'r' means open the file for reading
	with h5py.File(file_path, 'r') as f:
		# Access the dataset by its name
		dset = f[data_name]
		
		# Read the entire dataset into a NumPy array in memory
		loaded_data = dset[:]
	
	end_time = time.time()
	print(f"Load h5 successful in {end_time - start_time:.4f} seconds.", flush=True)
	return loaded_data
# ==================================================================

def simple_run(day_code, start=200, stop=300, step=1, remark=""):
	# configure file paths
	HST_FILE = os.path.join("/Users/linfel/didymos/hst_raw_JianyangLi/", day_hstfile_mapping[day_code])
	
	SIMU_DATA_DIR = ("/Users/linfel/didymos/"
									 f"data_high_longterm_snapshot_data/{day_code}_interp")
	RUN_NUMBERS = range(start, stop+1, step)

	DAY0_FILE = "/Users/linfel/didymos/data_high_shortterm_snapshot_data/day_0/001_snapshots.pkl"
	
	ROI_FILE = f"/Users/linfel/didymos/longterm_anal/{day_code}/day_64.44_tail_mask_NuclRm.npy"
	
	OUTPUT_DIR=f"/Users/linfel/didymos/longterm_anal/{day_code}_NuclRm_AutoMask_LogFit_Ifloor2/{day_code}_{start}-{stop}"
	if remark!="": OUTPUT_DIR += f"_{remark}"
	os.makedirs(OUTPUT_DIR, exist_ok=True)

	print(f"\n{'='*42}\nRunning {day_code}{' '*5}{start}--{stop}{' '*5}step={step}\n{'='*42}")

	# process HST image
	hst_data, x_km, y_km, pixel_km = process_hst(HST_FILE, day_code, OUTPUT_DIR)

	# get particle radial groups from day_0 data
	rgs = map_radial_particle_groups(DAY0_FILE)

	# calculate intensity from simulation results
	sim_stack, radius, distance_away, Np , rgi= process_simu_intensity(SIMU_DATA_DIR, RUN_NUMBERS, x_km, y_km, rgs)
	
	# load the 1D flat ROI (Region of Interest)
	roi_flat = np.load(ROI_FILE)
	print(f"ROI file: {ROI_FILE}", flush=True)
	
	# fit the weights
	weights, errors, I_fit = fit_weight(sim_stack, hst_data, roi_flat)
	
	# save the data
	np.savetxt(os.path.join(OUTPUT_DIR, 'w_r.csv'),
	          np.array([radius, weights, errors, Np, rgi]).T,
						fmt='%.8e', delimiter=',',
						header='radius,weights,errors,Np,radial_group',
						comments='')
	save_array_to_h5(os.path.join(OUTPUT_DIR, 'I_fit.h5'), 'intensity', I_fit)
	
	loaded_I_fit = load_array_from_h5(os.path.join(OUTPUT_DIR, 'I_fit.h5'), 'intensity')
	is_identical = np.allclose(I_fit, loaded_I_fit, rtol=1e-14, atol=1e-14)
	print(f"Verification: Are original and loaded arrays identical? {is_identical}", flush=True)

	# Calculate total mass of ejecta tail
	constrain_mass(OUTPUT_DIR)

	# make plots
	fitting_scatterplot(I_fit, hst_data, OUTPUT_DIR, roi_flat)
	vmin = [-8,-7,-6,-5,-4,-3]
	for value in vmin:
		plot_fitted_image(I_fit, pixel_km, value, OUTPUT_DIR)
	#plot_w_r(radius, weights, errors, OUTPUT_DIR)

def fit_different_regions():
	day_code = "day_64.44"
	hst_file = os.path.join("/home/linfel/linfel_data/hst_raw_JianyangLi/", day_hstfile_mapping[day_code])
	
	output_dir = f"/home/linfel/linfel_data/longterm_anal/{day_code}_380-450"
	os.makedirs(output_dir, exist_ok=True)
	
	# process HST image
	hst_data, x_km, y_km, pixel_km = process_hst(hst_file, day_code, output_dir)

	# calculate intensity from simulation results
	simu_data_dir = ("/home/linfel/linfel_data/"
									 f"data_high_longterm_snapshot_data/{day_code}_interp")
	RUN_NUMBERS = range(380, 451)
	sim_stack, radius, distance_away = process_simu_intensity(simu_data_dir, RUN_NUMBERS, x_km, y_km)

	ny, nx = hst_data.shape
	region_dict = {'1': [0, nx, 0, ny],
		             '2': [0, nx, int(0.25*ny), int(0.75*ny)],
	               '3': [0, nx, 0, int(0.75*ny)],
	               '4': [0, nx, int(0.25*ny), ny],
	               '5': [int(0.375*nx), nx, 0, ny],
	               '6': [int(0.375*nx), nx, int(0.25*ny), int(0.75*ny)],
	               '7': [int(0.4*nx), nx, int(0.4*ny), int(0.65*ny)],
								}

	region_dict = {'1': [int(0.55*nx), nx, int(0.4*ny), int(0.65*ny)],}
	
	for region_key, region_range in region_dict.items():
		print(f"# working on region {region_key}", flush=True)
		subdir = os.path.join(output_dir, f"region{region_key}")
		os.makedirs(subdir, exist_ok=True)
		
		# crop spatial range
		ix_low = region_range[0]
		ix_up  = region_range[1]
		iy_low = region_range[2]
		iy_up  = region_range[3]
		hst_crop = hst_data[iy_low:iy_up, ix_low:ix_up]
		sim_crop = sim_stack[iy_low:iy_up, ix_low:ix_up, :]
		
		# fit the weights
		weights, errors, I_fit = fit_weight(sim_crop, hst_crop)
		
		# save the data
		np.savetxt(os.path.join(subdir, 'w_r.csv'), np.array([radius, weights, errors]).T, fmt='%.8e', delimiter=',')
		save_array_to_h5(os.path.join(subdir, 'I_fit.h5'), 'intensity', I_fit)

		loaded_I_fit = load_array_from_h5(os.path.join(subdir, 'I_fit.h5'), 'intensity')
		is_identical = np.allclose(I_fit, loaded_I_fit, rtol=1e-14, atol=1e-14)
		print(f"Verification: Are original and loaded arrays identical? {is_identical}")

		# make plots
		fitting_scatterplot(I_fit, hst_crop, subdir)
		plot_fitted_image(I_fit, pixel_km, subdir)
		plot_w_r(radius, weights, errors, subdir)

def get_HST_image():
	#day_list = ["day_0.34", "day_0.74", "day_1.14", "day_1.74", "day_2.15", "day_3.72", "day_4.72"]
	#day_list = ["day_5.70", "day_11.86", "day_14.91", "day_64.44"]
	#day_list = ["day_1.14", "day_5.70", "day_11.86", "day_14.91"]
	day_list = ["day_83.77", "day_131.29"]
	for day_code in day_list:
		hst_file = os.path.join("/Users/linfel/didymos/hst_raw_JianyangLi/", day_hstfile_mapping[day_code])
		output_dir = f"/Users/linfel/didymos/longterm_anal/{day_code}"
		os.makedirs(output_dir, exist_ok=True)
		
		# process HST image
		hst_data, x_km, y_km, pixel_km = process_hst(hst_file, day_code, output_dir)

def w_r_from_txt():
	segments = [slice(10,60),slice(60,None) ]
	data = np.genfromtxt(f"/home/linfel/linfel_data/shortterm_anal/day_5.70_200-360_fabio/w_r.csv", delimiter=',')
	plot_w_r(data[:,0], data[:,1], data[:,2],
	         f"/home/linfel/linfel_data/shortterm_anal/day_5.70_200-360_fabio", segments=segments)

def constrain_mass(wdir):
	# density of dust particle
	rho = 3000  # kg/m3

	# read fitted weights
	wt_data = np.genfromtxt(os.path.join(wdir, "w_r.csv"), delimiter=',', skip_header=1)

	# calculate total mass
	rp = wt_data[:, 0]
	wt = wt_data[:, 1]
	Np = wt_data[:, 3]
	tot_mass = np.sum(Np * wt * rho * 4/3 * np.pi * rp**3)

	with open(os.path.join(wdir, "tot_mass.txt"), "a") as f:
		f.write(f"Total mass:{tot_mass:.4e} kg\n")

def batch_run1():
	simple_run("day_11.86", start=260, stop=380, step=1, remark="step1")
	simple_run("day_11.86", start=260, stop=430, step=1, remark="step1")
	simple_run("day_11.86", start=260, stop=480, step=1, remark="step1")

def batch_run2():
	day_code = "day_64.44"
	start = 370
	stops = [480, 490, 500]
	steps = [8, 4, 2, 1]

	for step in steps:
		for stop in stops:
			simple_run(day_code, start=start, stop=stop, step=step, remark=f"step{step}")

if __name__ == "__main__":
	batch_run2()
	#fit_different_regions()
	#w_r_from_txt()
	#constrain_mass()
	#get_HST_image()
