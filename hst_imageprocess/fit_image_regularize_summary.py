# Fit HST image using Fabio's method for scattering calculation.

import time
import argparse
import csv
import os, pickle
import tempfile
import h5py
import numpy as np
from scipy.optimize import least_squares
from astropy.io import fits
from datetime import datetime
try:
	import miepython as mie
except ImportError:
	mie = None

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from coordinates import position_dict, day_hstfile_mapping
from render_synthetic import plot_fitted_image

# -----------------------------
# User-adjustable regularization
# -----------------------------
REGULARIZATION_MODE = None
# Options:
# None
# "first_difference_log_weight"
# "second_difference_log_weight"
# "both"

REG_LAMBDA_FIRST = 0.0
REG_LAMBDA_SECOND = 0.0
REG_WEIGHT_FLOOR = 1e-30
# Lambdas scale derivative penalties integrated over x = log10(radius), so retune them after changing grids.

MIN_FIT_PARTICLE_FRACTION = 0.01  # Active only when f_j_fit is strictly greater.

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

def finite_min_max(data):
	finite = data[np.isfinite(data)]
	if finite.size == 0:
		return np.nan, np.nan
	return float(np.min(finite)), float(np.max(finite))

def load_observation_image(file_path, day_code, data_name, output_dir):
	"""Load either a FITS HST image or an H5 artificial image and plot it in log scale."""
	ext = os.path.splitext(file_path)[1].lower()
	header = {}
	if ext in [".fits", ".fit", ".fts"]:
		image_kind = "hst"
		with fits.open(file_path) as hdul:
			loaded_data = np.asarray(hdul[0].data, dtype=float)
			header = hdul[0].header
	elif ext in [".h5", ".hdf5"]:
		image_kind = "artificial"
		with h5py.File(file_path, 'r') as f:
			# Access the dataset by its name
			dset = f[data_name]
			# Read the entire dataset into a NumPy array in memory
			loaded_data = np.asarray(dset[:], dtype=float)
	else:
		raise ValueError(f"Unsupported image file extension: {file_path}")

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
	ny, nx = loaded_data.shape
	x_km = np.arange(nx+1) * pixel_km
	y_km = np.arange(ny+1) * pixel_km
	x_km = x_km - x_km[-1]/2
	y_km = y_km - y_km[-1]/2
	X, Y = np.meshgrid(x_km, y_km)   # km

	# Plot HST observation
	plot_data = np.full_like(loaded_data, 1e-20, dtype=float)
	positive = np.isfinite(loaded_data) & (loaded_data > 0.0)
	plot_data[positive] = loaded_data[positive]
	log10_data = np.log10(plot_data)
	orientat = header.get('ORIENTAT', 'N/A') if header else 'N/A'
	utc_mid = header.get('UTC-MID', 'N/A') if header else 'N/A'
	plt.figure(figsize=(8, 8))
	pc = plt.pcolormesh(X, Y, log10_data, cmap='cividis', shading='auto', vmin=-8, vmax=-2)#np.nanmax(log10_data))
	
	plt.xlabel('X Distance (km)')
	plt.ylabel('Y Distance (km)')
	plt.title(f'{os.path.basename(file_path)}\n{nx}*{ny} pixel: {pixel_km:.1f}km, UTC-MID: {utc_mid}')
	plt.grid(True, linestyle='--', linewidth=0.1, color='red', alpha=0.7)
	plt.gca().set_aspect('equal', adjustable='box')

	cbar = plt.colorbar(pc, orientation='horizontal', pad=0.07, shrink=0.6, aspect=30)  # pad adjusts spacing
	cbar.set_label(r'$\log_{10}$(Brightness) [$W m^{-2} \mu m^{-1} sr^{-1}$]')

	plt.tight_layout()
	image_file = os.path.join(output_dir, f'{image_kind}_image_{day_code}.png')
	plt.savefig(image_file, dpi=300, bbox_inches='tight', pad_inches=0.1)
	#plt.show()
	plt.close()

	finite_min, finite_max = finite_min_max(loaded_data)
	print(f"Image metadata:\n orientation: {orientat}\n time: {utc_mid}", flush=True)
	return loaded_data, x_km, y_km, pixel_km, {
		"file_path": file_path,
		"file_type": image_kind,
		"data_name": data_name if image_kind == "artificial" else "N/A",
		"image_file": image_file,
		"utc_mid": utc_mid,
		"orientat": orientat,
		"shape": loaded_data.shape,
		"pixel_km": pixel_km,
		"finite_count": int(np.isfinite(loaded_data).sum()),
		"nan_count": int(np.isnan(loaded_data).sum()),
		"inf_count": int(np.isinf(loaded_data).sum()),
		"positive_count": int((np.isfinite(loaded_data) & (loaded_data > 0.0)).sum()),
		"zero_count": int((np.isfinite(loaded_data) & (loaded_data == 0.0)).sum()),
		"negative_count": int((np.isfinite(loaded_data) & (loaded_data < 0.0)).sum()),
		"finite_min": finite_min,
		"finite_max": finite_max,
	}

def process_simu_intensity(simu_data_dir, RUN_NUMBERS, x_km, y_km, *, return_count_maps=False):
	"""Project brightness; optionally return unweighted particle maps as a fourth item."""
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
	count_maps = []
	rlist = []
	Np_list = []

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
		x_proj = r_dust @ l1    # x coordinate
		y_proj = r_dust @ l2    # y coordinate

		# 2D irradiance map on the projected view plane
		irrad_map, _, _ = np.histogram2d(  # irradiance of each pixel (W m-2 um-1)
			x_proj,        # x coordinate
			y_proj,        # y coordinate
			bins=[xedges, yedges],
			weights=E_radio,
			density=False  # Set True if you want normalized density
		)
		irrad_map = irrad_map.T
		if return_count_maps:
			counts, _, _ = np.histogram2d(x_proj, y_proj, bins=[xedges, yedges])
			count_maps.append(counts.T.astype(np.int64))

		# Consider solid angle of pixel to align the unit as HST data
		# and consider WFC3 F350LP filter
		E_filter = 2.7554e-8  # W m-2 um-1
		irrad_map *= (E_filter/E_vega / pixel_fov**2) # W m-2 um-1 sr-1
		
		irrad_maps.append(irrad_map)
		rlist.append(radius_dust)
		assert len(r_dust) == len(x_proj), f"len(r_dust) must equal len(x_proj) ({len(x_proj)})"
		Np_list.append(len(r_dust))

	sim_stack = np.stack(irrad_maps, axis=-1)  # shape: (ny, nx, n_sizes)
	
	result = (sim_stack, np.array(rlist), np.array(Np_list))
	if return_count_maps:
		return result + (np.stack(count_maps, axis=-1),)
	return result

def log_weight_values(weights):
	return np.log10(weights + REG_WEIGHT_FLOOR)

def log_radius_derivatives(weights, radius):
	"""Return derivatives of log weight on a nonuniform log10(radius) grid."""
	u = log_weight_values(weights)
	x = np.log10(np.asarray(radius, dtype=float))
	if u.shape != x.shape:
		raise ValueError("weights and radius must have the same shape.")
	if np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0.0):
		raise ValueError("radius must contain finite, positive, strictly increasing values.")

	dx = np.diff(x)
	first_derivative = np.diff(u) / dx
	if len(u) < 3:
		return first_derivative, dx, np.array([]), np.array([])

	second_width = 0.5 * (dx[:-1] + dx[1:])
	second_derivative = np.diff(first_derivative) / second_width
	return first_derivative, dx, second_derivative, second_width

def regularization_residuals(weights, radius):
	"""Return log-weight derivative penalties on the log10(radius) grid."""
	if REGULARIZATION_MODE is None:
		return np.array([], dtype=float)

	first_derivative, first_width, second_derivative, second_width = log_radius_derivatives(weights, radius)
	residuals = []

	if REGULARIZATION_MODE in ["first_difference_log_weight", "both"]:
		if REG_LAMBDA_FIRST > 0.0 and first_derivative.size:
			residuals.append(np.sqrt(REG_LAMBDA_FIRST * first_width) * first_derivative)

	if REGULARIZATION_MODE in ["second_difference_log_weight", "both"]:
		if REG_LAMBDA_SECOND > 0.0 and second_derivative.size:
			residuals.append(np.sqrt(REG_LAMBDA_SECOND * second_width) * second_derivative)

	if not residuals:
		return np.array([], dtype=float)

	return np.concatenate(residuals)

def data_residuals_chi_square(weights, I_models, I_obs, sigma_bg):
	I_fit = I_models @ weights
	if np.any(~np.isfinite(I_fit)):
		return np.full_like(I_obs, 1e30)
	return (I_obs - I_fit) / sigma_bg

def residuals_chi_square(weights, I_models, I_obs, sigma_bg, radius):
	data_residuals = data_residuals_chi_square(weights, I_models, I_obs, sigma_bg)
	reg_residuals = regularization_residuals(weights, radius)
	if reg_residuals.size == 0:
		return data_residuals
	return np.concatenate([data_residuals, reg_residuals])

def prepare_linear_fit_inputs(simu, obsr, roi_mask_1d):
	"""Keep finite observation and model pixels inside ROI for linear-intensity fitting."""
	N_basis = np.shape(simu)[-1]
	fit_input_X = simu.reshape(-1, N_basis)  # shape: (ny*nx, N_basis)
	fit_input_Y = obsr.flatten()             # shape: (ny*nx)

	finite_obs = np.isfinite(fit_input_Y)
	finite_basis = np.all(np.isfinite(fit_input_X), axis=1)
	valid_mask = finite_obs & finite_basis

	if roi_mask_1d.shape != valid_mask.shape:
		raise ValueError("ROI mask shape must match the flattened image shape.")
	combined_mask = valid_mask & roi_mask_1d

	return fit_input_X, fit_input_Y, fit_input_X[combined_mask, :], fit_input_Y[combined_mask], combined_mask

def calculate_basis_observability(fit_input_X, fit_input_X_filtered, combined_mask, sigma_bg):
	"""Measure each basis map's flux coverage and noise-weighted ROI strength."""
	positive_X = np.where(np.isfinite(fit_input_X) & (fit_input_X > 0.0), fit_input_X, 0.0)
	full_flux = np.sum(positive_X, axis=0)
	roi_flux = np.sum(positive_X[combined_mask], axis=0)
	a_j = np.linalg.norm(fit_input_X_filtered / sigma_bg, axis=0)
	max_a = np.max(a_j, initial=0.0)
	s_j = a_j / max_a if max_a > 0.0 else np.zeros_like(a_j)
	return {
		"full_flux": full_flux,
		"roi_flux": roi_flux,
		"a_j": a_j,
		"s_j": s_j,
	}

def calculate_particle_coverage(count_stack, Np, roi_mask_1d):
	"""Fraction of all dataset particles projected into a supplied pixel mask."""
	count_stack = np.asarray(count_stack)
	Np = np.asarray(Np)
	roi_mask_1d = np.asarray(roi_mask_1d, dtype=bool)
	if count_stack.ndim != 3 or Np.shape != (count_stack.shape[-1],):
		raise ValueError("Particle count maps and total counts must match the basis datasets.")
	if roi_mask_1d.shape != (np.prod(count_stack.shape[:2]),):
		raise ValueError("ROI mask shape must match the flattened particle count map.")
	if np.any(~np.isfinite(count_stack)) or np.any(count_stack < 0) or np.any(~np.isfinite(Np)) or np.any(Np < 0):
		raise ValueError("Particle counts must be finite and nonnegative.")
	Np_roi = count_stack.reshape(-1, count_stack.shape[-1])[roi_mask_1d].sum(axis=0)
	if np.any(count_stack.sum(axis=(0, 1)) > Np):
		raise ValueError("In-image particle counts cannot exceed total dataset counts.")
	f_j = np.divide(Np_roi, Np, out=np.full(Np.shape, np.nan), where=Np > 0)
	return {"Np_roi": Np_roi, "f_j": f_j}

def fit_weight(simu, obsr, roi_mask_1d, radius, sigma_bg, *, count_stack, Np):
	"""Fit bases exceeding the ROI particle-fraction cutoff; restore full-size outputs."""
	if sigma_bg is None or not np.isfinite(sigma_bg) or sigma_bg <= 0.0:
		raise ValueError("sigma_bg must be a positive finite background-noise standard deviation.")

	# set fitting input X and Y, then keep finite observation/model pixels inside ROI
	fit_input_X, fit_input_Y, fit_input_X_filtered, fit_input_Y_filtered, combined_mask = prepare_linear_fit_inputs(
		simu,
		obsr,
		roi_mask_1d,
	)
	N_basis = np.shape(simu)[-1]
	if fit_input_Y_filtered.size == 0:
		raise ValueError("No valid finite ROI pixels are available for linear-intensity fitting.")
	observability = calculate_basis_observability(
		fit_input_X,
		fit_input_X_filtered,
		combined_mask,
		sigma_bg,
	)

	if np.shape(count_stack) != np.shape(simu):
		raise ValueError("Particle count maps must match the intensity stack shape.")
	observability.update(calculate_particle_coverage(count_stack, Np, roi_mask_1d))
	fit_coverage = calculate_particle_coverage(count_stack, Np, combined_mask)
	observability["Np_roi_fit"] = fit_coverage["Np_roi"]
	observability["f_j_fit"] = fit_coverage["f_j"]
	active_basis = (np.asarray(Np) > 0) & (observability["f_j_fit"] > MIN_FIT_PARTICLE_FRACTION)
	observability["classification"] = np.where(active_basis, "active", "inactive")
	if not np.any(active_basis):
		raise ValueError(f"No basis datasets satisfy f_j_fit > {MIN_FIT_PARTICLE_FRACTION:g} in the valid fitted ROI.")

	# Fit and regularize only retained bases on their actual radius grid.
	fit_input_X_filtered = fit_input_X_filtered[:, active_basis]
	radius = np.asarray(radius)[active_basis]
	N_active = int(np.count_nonzero(active_basis))

	# --- min/max values ---
	sim_min = np.min(fit_input_X_filtered)
	sim_max = np.max(fit_input_X_filtered)
	hst_min = np.min(fit_input_Y_filtered)
	hst_max = np.max(fit_input_Y_filtered)

	# --- Formatted Print Statement ---
	# The f-string formatting aligns the text and numbers into clean columns.
	# :<20 means left-align in a 20-character space.
	# :>15.2e means right-align in a 15-character space, formatted in scientific notation with 2 decimals.
	print(f"{'':<20} {'min':>15} {'max':>15} \n",
	      f"{'-'*55} \n", # Optional: adds a separator line for clarity
	      f"{'Simulation':<20} {sim_min:>15.2e} {sim_max:>15.2e} \n",
	      f"{'HST Observation':<20} {hst_min:>15.2e} {hst_max:>15.2e}", flush=True)

	# set initial weights
	initial_weights = np.ones(N_active)
#	initial_weights = np.array([1.48607575e-01, 2.03574515e-01, 3.44638220e-01, 4.84672084e-01,
#															5.36902768e-01, 5.75193493e-01, 6.08559074e-01, 5.99757568e-01,
#															5.61236310e-01, 4.91978292e-01, 3.86263984e-01, 2.45922593e-01,
#															7.13588707e-09, 7.13588707e-09])

	# Define bounds: All weights must be between 0 and infinity
	lower_bounds = np.zeros(N_active)
	upper_bounds = np.ones(N_active) * np.inf # Or a physical upper limit

	# least square fitting
	result = least_squares(
		residuals_chi_square,
		initial_weights,
		bounds=(lower_bounds, upper_bounds),
		args=(fit_input_X_filtered, fit_input_Y_filtered, sigma_bg, radius),
		verbose=1 # Helpful to see the convergence path
	)
	final_weights = result.x

	# --- CALCULATE ERROR BARS (UNCERTAINTIES) ---
	# Use only the data-residual Jacobian rows for the covariance estimate.
	J_total = result.jac  # data residual rows followed by optional regularization residual rows
	r_total = result.fun
	m_data = fit_input_Y_filtered.size
	J_data = J_total[:m_data, :]
	r_data = r_total[:m_data]
	n_reg = max(0, len(r_total) - m_data)
	active_tol = 1e-12
	free_mask = final_weights > active_tol
	n_free = np.count_nonzero(free_mask)
	dof = m_data - n_free
	weight_errors = np.full_like(final_weights, np.nan)

	if n_free > 0 and dof > 0:
		J_data_free = J_data[:, free_mask]
		r_variance = np.sum(r_data**2) / dof
		try:
			C_free = r_variance * np.linalg.pinv(J_data_free.T @ J_data_free)
			weight_errors[free_mask] = np.sqrt(np.diag(C_free))
			print(f"dof={dof}, n_free={n_free}, r_variance={r_variance:.4e}", flush=True)
		except np.linalg.LinAlgError:
			print("Warning: Cannot calculate covariance matrix. J_data^T J_data is singular.", flush=True)
	else:
		print("Warning: Cannot estimate covariance; no free weights or non-positive dof.", flush=True)

	# Normalized data and regularization costs help compare the penalty scale with the image residual scale.
	chi2_data_per_pixel = np.sum(r_data**2) / m_data
	chi2_reg1_per_weight = np.nan
	chi2_reg2_per_weight = np.nan
	first_derivative, first_width, second_derivative, second_width = log_radius_derivatives(final_weights, radius)
	if first_derivative.size:
		chi2_reg1_per_weight = (
			REG_LAMBDA_FIRST * np.sum(first_width * first_derivative**2) / first_derivative.size
		)
	if second_derivative.size:
		chi2_reg2_per_weight = (
			REG_LAMBDA_SECOND * np.sum(second_width * second_derivative**2) / second_derivative.size
		)

	# Restore the original dataset order; excluded weights were not estimated.
	active_weights = final_weights
	active_errors = weight_errors
	final_weights = np.zeros(N_basis)
	weight_errors = np.full(N_basis, np.nan)
	final_weights[active_basis] = active_weights
	weight_errors[active_basis] = active_errors
	I_fit = (fit_input_X[:, active_basis] @ active_weights).reshape(np.shape(simu)[:2])

	fit_info = {
		"fit_space": "linear_intensity",
		"data_residual_model": "(I_obs - I_fit) / sigma_bg",
		"sigma_bg": float(sigma_bg),
		"fit_pixel_count": int(fit_input_Y_filtered.size),
		"success": bool(result.success),
		"status": int(result.status),
		"message": result.message,
		"nfev": result.nfev,
		"cost": float(result.cost),
		"active_tol": active_tol,
		"n_free": int(n_free),
		"dof": int(dof),
		"r_variance": float(r_variance) if n_free > 0 and dof > 0 else np.nan,
		"regularization_mode": REGULARIZATION_MODE,
		"lambda_first": REG_LAMBDA_FIRST,
		"lambda_second": REG_LAMBDA_SECOND,
		"weight_floor": REG_WEIGHT_FLOOR,
		"regularization_coordinate": "log10(radius_m)",
		"n_data_residuals": int(m_data),
		"n_regularization_residuals": int(n_reg),
		"chi2_data_per_pixel": float(chi2_data_per_pixel),
		"chi2_reg1_per_weight": float(chi2_reg1_per_weight),
		"chi2_reg2_per_weight": float(chi2_reg2_per_weight),
		"errors_use_data_jacobian_only": True,
		"observability_active_count": int(np.count_nonzero(observability["classification"] == "active")),
		"observability_inactive_count": int(np.count_nonzero(observability["classification"] == "inactive")),
	}
	return final_weights, weight_errors, I_fit, fit_info, observability

def save_weight_table(file_path, radius, weights, errors, Np, observability):
	"""Save fit results and per-basis observability while preserving legacy columns."""
	header = [
		"radius", "weights", "errors", "Np", "full_flux", "roi_flux",
		"a_j", "s_j", "f_j", "Np_roi", "Np_roi_fit", "f_j_fit", "classification",
	]
	columns = [radius, weights, errors, Np] + [
		observability[name] for name in header[4:]
	]
	with open(file_path, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(header)
		for row in zip(*columns):
			writer.writerow([f"{value:.8e}" for value in row[:-1]] + [row[-1]])

def fitting_scatterplot(I_fit, obsr, output_dir, roi_flat=None):
	x_raw = I_fit.flatten()
	y_raw = obsr.flatten()
	mask = np.isfinite(x_raw) & np.isfinite(y_raw)
	if roi_flat is not None and roi_flat.shape == mask.shape:
		mask &= roi_flat

	x_data = x_raw[mask]
	y_data = y_raw[mask]
	if x_data.size == 0:
		print("Warning: no finite pixels available for fit scatter plot.", flush=True)
		return

	# Find the combined min and max for both axes
	min_val = min(np.min(x_data), np.min(y_data))
	max_val = max(np.max(x_data), np.max(y_data))

	# Add a little padding to the range
	padding = (max_val - min_val) * 0.05
	axis_min = min_val - padding
	axis_max = max_val + padding
	axis_limits = [axis_min, axis_max]

	bin_edges = np.linspace(axis_min, axis_max, 251)

	# create 2D histogram for performance of model fit
	_den, _, _ = np.histogram2d( # particle density of each pixel
			x_data,        # x coordinate
			y_data,        # y coordinate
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

	plt.xlabel("Predicted Intensity")
	plt.ylabel("Observed Intensity")
	plt.title("Model Fit vs. Observation (Density Plot)")
	plt.legend(loc="lower right")
	plt.grid(True, linestyle='--', alpha=0.3)

	plt.savefig(os.path.join(output_dir,'modelfit_scatterplot.png'), dpi=300, bbox_inches='tight')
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

def write_fit_summary(output_dir, run_info, obs_info, sim_info, roi_info, fit_info, output_files, total_mass):
	"""Write a compact text summary for one fitting run."""
	summary_file = os.path.join(output_dir, "fit_summary.txt")
	lines = [
		"Fit Summary",
		"===========",
		f"created_at: {datetime.now().isoformat(timespec='seconds')}",
		f"script: {__file__}",
		"",
		"Run Settings",
		"------------",
		f"day_code: {run_info['day_code']}",
		f"start: {run_info['start']}",
		f"stop: {run_info['stop']}",
		f"step: {run_info['step']}",
		f"remark: {run_info['remark']}",
		"",
		"Observation Input",
		"-----------------",
		f"file_path: {obs_info['file_path']}",
		f"file_type: {obs_info['file_type']}",
		f"h5_dataset: {obs_info['data_name']}",
		f"utc_mid: {obs_info['utc_mid']}",
		f"orientat: {obs_info['orientat']}",
		f"shape: {obs_info['shape']}",
		f"pixel_km: {obs_info['pixel_km']:.8e}",
		f"finite_count: {obs_info['finite_count']}",
		f"nan_count: {obs_info['nan_count']}",
		f"inf_count: {obs_info['inf_count']}",
		f"positive_count: {obs_info['positive_count']}",
		f"zero_count: {obs_info['zero_count']}",
		f"negative_count: {obs_info['negative_count']}",
		f"finite_min: {obs_info['finite_min']:.8e}",
		f"finite_max: {obs_info['finite_max']:.8e}",
		"",
		"Simulation Input",
		"----------------",
		f"simu_data_dir: {sim_info['simu_data_dir']}",
		f"run_numbers: {sim_info['run_numbers']}",
		f"basis_count: {sim_info['basis_count']}",
		"",
		"ROI",
		"---",
		f"roi_file: {roi_info['roi_file']}",
		f"roi_shape: {roi_info['roi_shape']}",
		f"roi_flat_shape: {roi_info['roi_flat_shape']}",
		f"roi_pixel_count: {roi_info['roi_pixel_count']}",
		f"fit_pixel_count: {fit_info['fit_pixel_count']}",
		"",
		"Basis Observability",
		"-------------------",
		"full_flux: sum(max(basis_pixel, 0)) over the full image",
		"roi_flux: sum(max(basis_pixel, 0)) over fitted ROI pixels",
		"Np: all particles in each basis dataset, including particles outside the image",
		"Np_roi: particles projected into the supplied geometric ROI (before finite-pixel filtering)",
		"f_j: Np_roi / Np; NaN for an empty dataset (particle fraction, not brightness fraction)",
		"a_j: L2 norm of basis ROI pixels / sigma_bg",
		"s_j: a_j / max(a_j)",
		"Np_roi_fit: particles projected into valid finite fitted ROI pixels",
		"f_j_fit: Np_roi_fit / Np; NaN for an empty dataset",
		f"classification: active when Np > 0 and f_j_fit > {MIN_FIT_PARTICLE_FRACTION:g}; otherwise inactive",
		"classification_use: inactive bases excluded from fitting and regularization; weights=0, errors=NaN",
		"regularization_basis_grid: retained active radii only",
		f"active_basis_count: {fit_info['observability_active_count']}",
		f"inactive_basis_count: {fit_info['observability_inactive_count']}",
		"diagnostic_table: w_r.csv",
		"",
		"Least Squares",
		"-------------",
		f"fit_space: {fit_info['fit_space']}",
		f"data_residual_model: {fit_info['data_residual_model']}",
		f"sigma_bg: {fit_info['sigma_bg']:.8e}",
		f"bg_noise_file: {fit_info['bg_noise_file']}",
		f"background_method: {fit_info['background_method']}",
		f"background_level: {fit_info['background_level']:.8e}",
		f"noise_seed: {fit_info['noise_seed']}",
		"exported_intensity: I_fit_signal + background_level + Normal(0, sigma_bg)",
		"signal_dataset: intensity_signal (background and noise excluded)",
		f"success: {fit_info['success']}",
		f"status: {fit_info['status']}",
		f"message: {fit_info['message']}",
		f"nfev: {fit_info['nfev']}",
		f"cost: {fit_info['cost']:.8e}",
		f"active_tol: {fit_info['active_tol']:.8e}",
		f"n_free: {fit_info['n_free']}",
		f"dof: {fit_info['dof']}",
		f"r_variance: {fit_info['r_variance']:.8e}",
		"",
		"Regularization",
		"--------------",
		f"regularization_mode: {fit_info['regularization_mode']}",
		f"lambda_first: {fit_info['lambda_first']:.8e}",
		f"lambda_second: {fit_info['lambda_second']:.8e}",
		f"weight_floor: {fit_info['weight_floor']:.8e}",
		f"regularization_coordinate: {fit_info['regularization_coordinate']}",
		f"n_data_residuals: {fit_info['n_data_residuals']}",
		f"n_regularization_residuals: {fit_info['n_regularization_residuals']}",
		f"chi2_data_per_pixel: {fit_info['chi2_data_per_pixel']:.8e}",
		f"chi2_reg1_per_weight: {fit_info['chi2_reg1_per_weight']:.8e}",
		f"chi2_reg2_per_weight: {fit_info['chi2_reg2_per_weight']:.8e}",
		f"errors_use_data_jacobian_only: {fit_info['errors_use_data_jacobian_only']}",
		"",
		"Outputs",
		"-------",
		f"output_dir: {output_dir}",
		f"total_mass_kg: {total_mass:.8e}",
	]
	lines.extend(f"{name}: {path}" for name, path in output_files.items())

	with open(summary_file, "w") as f:
		f.write("\n".join(lines) + "\n")
	return summary_file


BACKGROUND_METHOD = "method1_iterative_robust_median_mad"


def load_background_noise(bg_noise_file):
	"""Read the measured HST background and Gaussian noise standard deviation."""
	with open(bg_noise_file, newline="", encoding="utf-8") as handle:
		for row in csv.DictReader(handle):
			if row["method"] == BACKGROUND_METHOD:
				background_level = float(row["background_level"])
				sigma_bg = float(row["noise_std"])
				if not np.isfinite(background_level):
					raise ValueError("background_level must be finite.")
				if not np.isfinite(sigma_bg) or sigma_bg <= 0:
					raise ValueError("noise_std must be finite and positive.")
				return background_level, sigma_bg
	raise ValueError(f"Method {BACKGROUND_METHOD!r} not found in {bg_noise_file}")


def simple_run(day_code, HST_FILE, SIMU_DATA_DIR, ROI_FILE, base_output,
							 start=200, stop=300, step=1, remark="", save_fit_h5=True, bg_noise_file=None,
							 observation_data=None, simulation_data=None, noise_seed=0):
	"""Fit background-subtracted data and export signal + measured background + Gaussian noise."""
	if bg_noise_file is None:
		raise ValueError("bg_noise_file is required to read background_level and noise_std.")
	background_level, sigma_bg = load_background_noise(bg_noise_file)
	# configure run-specific paths
	RUN_NUMBERS = range(start, stop+1, step)
	OUTPUT_DIR=os.path.join(base_output, f"{day_code}_{start}-{stop}")
	if remark!="": OUTPUT_DIR += f"_{remark}"
	os.makedirs(OUTPUT_DIR, exist_ok=True)

	print(f"\n{'='*42}\nRunning {day_code}{' '*5}{start}--{stop}{' '*5}step={step}\n{'='*42}")

	# Load inputs here for standalone runs, or reuse driver-prepared arrays.
	if observation_data is None:
		observation_data = load_observation_image(HST_FILE, day_code, 'intensity', OUTPUT_DIR)
	hst_data, x_km, y_km, pixel_km, obs_info = observation_data

	if simulation_data is None:
		simulation_data = process_simu_intensity(
			SIMU_DATA_DIR, RUN_NUMBERS, x_km, y_km, return_count_maps=True
		)
	if len(simulation_data) != 4:
		raise ValueError("Prepared simulation_data requires particle count maps; use return_count_maps=True.")
	sim_stack, radius, Np, count_stack = simulation_data
	if count_stack.shape != sim_stack.shape:
		raise ValueError("Particle count maps must match the intensity stack shape.")
	if sim_stack.shape[-1] != len(RUN_NUMBERS) or len(radius) != len(RUN_NUMBERS):
		raise ValueError("Prepared simulation data does not match the requested run-number range")
	
	# load the ROI (Region of Interest) and flatten to 1D
	roi = np.load(ROI_FILE)
	if roi.ndim == 2: roi_flat = roi.ravel()
	elif roi.ndim == 1: roi_flat = roi
	else:
		raise ValueError(
			f"ROI must be a 1D or 2D array, but {ROI_FILE} has shape {roi.shape}"
		)
	if roi.ndim == 2 and roi.shape != hst_data.shape:
		raise ValueError("2D ROI shape must match the observation image shape.")
	roi_flat = roi_flat.astype(bool, copy=False)
	
	# fit the weights
	weights, errors, I_fit_signal, fit_info, observability = fit_weight(
		sim_stack, hst_data - background_level, roi_flat, radius, sigma_bg, count_stack=count_stack, Np=Np
	)
	
	# Noise is applied after optimization and never enters the fitted residuals.
	rng = np.random.default_rng(noise_seed)
	I_fit = I_fit_signal + background_level + rng.normal(0.0, sigma_bg, size=I_fit_signal.shape)
	fit_info.update({
		"bg_noise_file": os.fspath(bg_noise_file),
		"background_method": BACKGROUND_METHOD,
		"background_level": background_level,
		"noise_seed": noise_seed,
		"data_residual_model": "(I_obs - background_level - I_fit_signal) / sigma_bg",
	})

	# save the data
	wr_file = os.path.join(OUTPUT_DIR, 'w_r.csv')
	ifit_file = os.path.join(OUTPUT_DIR, 'I_fit.h5')
	save_weight_table(wr_file, radius, weights, errors, Np, observability)
	if save_fit_h5:
		save_array_to_h5(ifit_file, 'intensity', I_fit)
		with h5py.File(ifit_file, "a") as handle:
			handle.create_dataset("intensity_signal", data=I_fit_signal, compression="gzip", compression_opts=4)
			handle.attrs["bg_noise_file"] = os.fspath(bg_noise_file)
			handle.attrs["background_method"] = BACKGROUND_METHOD
			handle.attrs["background_level"] = background_level
			handle.attrs["noise_std"] = sigma_bg
			handle.attrs["noise_seed"] = str(noise_seed)
			handle.attrs["intensity_model"] = "intensity_signal + background_level + Normal(0, noise_std)"
		loaded_I_fit = load_array_from_h5(ifit_file, 'intensity')
		is_identical = np.allclose(I_fit, loaded_I_fit, rtol=1e-14, atol=1e-14)
		print(f"Verification: Are original and loaded arrays identical? {is_identical}", flush=True)

	# Calculate total mass of ejecta tail
	total_mass = constrain_mass(OUTPUT_DIR)

	# make plots
	scatter_file = os.path.join(OUTPUT_DIR,'modelfit_scatterplot_.png')
	fitting_scatterplot(I_fit, hst_data, OUTPUT_DIR, roi_flat)
	vmin = [-8,-7,-6]
	fitted_image_files = {}
	for value in vmin:
		fitted_image_files[f"fitted_image_vmin{value}"] = os.path.join(OUTPUT_DIR, f"fitted_image_vmin{value}.png")
		plot_fitted_image(I_fit.copy(), pixel_km, value, fitted_image_files[f"fitted_image_vmin{value}"])
	#plot_w_r(radius, weights, errors, OUTPUT_DIR)

	output_files = {
		"observation_image": obs_info["image_file"],
		"w_r_csv": wr_file,
		"total_mass_txt": os.path.join(OUTPUT_DIR, "tot_mass.txt"),
		"scatter_plot": scatter_file,
	}
	if save_fit_h5:
		output_files["I_fit_h5"] = ifit_file
	output_files.update(fitted_image_files)
	summary_file = write_fit_summary(
		OUTPUT_DIR,
		{"day_code": day_code, "start": start, "stop": stop, "step": step, "remark": remark},
		obs_info,
		{
			"simu_data_dir": SIMU_DATA_DIR,
			"run_numbers": list(RUN_NUMBERS),
			"basis_count": int(sim_stack.shape[-1]),
		},
		{
			"roi_file": ROI_FILE,
			"roi_shape": roi.shape,
			"roi_flat_shape": roi_flat.shape,
			"roi_pixel_count": int(np.count_nonzero(roi_flat)),
		},
		fit_info,
		output_files,
		total_mass,
	)
	print(f"Summary written to {summary_file}", flush=True)
	return {
		"output_dir": OUTPUT_DIR,
		"radius": radius,
		"weights": weights,
		"errors": errors,
		"Np": Np,
		"pixel_km": pixel_km,
		"total_mass": total_mass,
		"background_level": background_level,
		"sigma_bg": sigma_bg,
		"summary_file": summary_file,
	}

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
		load_observation_image(hst_file, day_code, 'intensity', output_dir)

def write_mass_summary(wdir, original_mass, powerlaw_mass=None):
	"""Write deterministic labeled mass results for one image fit."""
	lines = [f"original_fit_mass_kg: {original_mass:.8e}"]
	if powerlaw_mass is not None:
		lines.append(f"smooth_powerlaw_mass_kg: {powerlaw_mass:.8e}")
	with open(os.path.join(wdir, "tot_mass.txt"), "w") as f:
		f.write("\n".join(lines) + "\n")


def constrain_mass(wdir, weight_filename="w_r.csv", write=True):
	"""Calculate ejecta mass from named radius, weights, and Np CSV columns."""
	# density of dust particle
	rho = 3000  # kg/m3

	with open(os.path.join(wdir, weight_filename), newline="", encoding="utf-8") as handle:
		rows = list(csv.DictReader(handle))
	rp = np.array([float(row["radius"]) for row in rows])
	wt = np.array([float(row["weights"]) for row in rows])
	Np = np.array([float(row["Np"]) for row in rows])
	tot_mass = np.sum(Np * wt * rho * 4/3 * np.pi * rp**3)

	if write:
		write_mass_summary(wdir, tot_mass)
	return tot_mass

def parse_args():
	parser = argparse.ArgumentParser(description="Fit HST image in linear intensity space.")
	parser.add_argument(
		"--bg-noise-file",
		required=True,
		help="Background CSV containing background_level and noise_std for the robust method.",
	)
	return parser.parse_args()

def batch_run(bg_noise_file):
	day_code = "day_64.44"
	start = 370
	stops = [480, 490, 500]
	steps = [8, 4, 2, 1]
	
	# ---------------------------------
	# Path for fitting artificial image
	# ---------------------------------
	#HST_FILE = "/Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed/day_64.44_370-500_step1/I_artif_scale1.h5"
	#SIMU_DATA_DIR = f"/Users/linfel/didymos/data_high_longterm_snapshot_data/{day_code}_interp"
	#ROI_FILE = f"/Users/linfel/didymos/test_tail_extraction/{day_code}/mask_auto/tail_mask_NuclRm.npy"
	#base_output = f"/Users/linfel/didymos/test_tail_extraction/{day_code}_artif_Noise_BGfixed/fits_regtest_scale1_lam1_{REG_LAMBDA_FIRST}"

	# ---------------------------------
	# Path for fitting real HST image
	# ---------------------------------
	HST_FILE = os.path.join("/Users/linfel/didymos/hst_raw_JianyangLi/", day_hstfile_mapping[day_code])
	SIMU_DATA_DIR = f"/Users/linfel/didymos/data_high_longterm_snapshot_data/{day_code}_interp"
	ROI_FILE = f"/Users/linfel/didymos/longterm_anal/{day_code}/day_64.44_tail_mask_NuclRm.npy"
	base_output = f"/Users/linfel/didymos/longterm_anal/{day_code}_AutoMask_NuclRm_LinearChiSq_Reg_Lam1_{REG_LAMBDA_FIRST}"

	for step in steps:
		for stop in stops:
			simple_run(
				day_code=day_code,
				HST_FILE=HST_FILE,
				SIMU_DATA_DIR=SIMU_DATA_DIR,
				ROI_FILE=ROI_FILE,
				base_output=base_output,
				start=start,
				stop=stop,
				step=step,
				remark=f"step{step}",
				save_fit_h5=False,
				bg_noise_file=bg_noise_file,
			)

if __name__ == "__main__":
	args = parse_args()
	batch_run(args.bg_noise_file)
	#get_HST_image()
	#constrain_mass()
