import os, pickle, datetime
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import h5py
from astropy.io import fits
import miepython as mie
from coordinates import r_sky_north, position_dict, day_hstfile_mapping, day_time_mapping

def process_hst(hst_file, day_code, output_dir, plot_or_not):
# Load FITS image
	with fits.open(hst_file) as hdul:
			hst_data = hdul[0].data  # assuming image is in HDU 0
			header = hdul[0].header

# Show metadata
	orientat = header.get('ORIENTAT', 'N/A')
	utc_mid = header.get('UTC-MID', 'N/A')
	print(f"HST image metadata:\n orientation: {orientat}\n time: {utc_mid}")

# clean data, set background to 1e-20, and logarithmic brightness scale
	hst_data[hst_data < 0] = 0
	hst_data[np.isnan(hst_data)] = 0
	log10_hst = np.log10(hst_data + 1e-20)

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

	if plot_or_not:
		import matplotlib.pyplot as plt
		# Plot HST observation
		plt.figure(figsize=(8, 8))
		pc = plt.pcolormesh(X, Y, log10_hst, cmap='cividis', shading='auto', vmin=-8, vmax=np.nanmax(log10_hst))

		cbar = plt.colorbar(pc, orientation='horizontal', pad=0.1, shrink=0.8, aspect=30)  # pad adjusts spacing
		cbar.set_label(r'$\log_{10}$(Pixel Value)')

		plt.gca().set_aspect('equal', adjustable='box')
		plt.xlabel('X Distance (km)')
		plt.ylabel('Y Distance (km)')
		plt.title(f'HST Image on {utc_mid}')
		plt.grid(True, linestyle='--', linewidth=0.1, color='red', alpha=0.7)
		plt.tight_layout()

		plt.savefig(os.path.join(output_dir, f'hst_image_{day_code}.png'), dpi=300, bbox_inches='tight')
		#plt.show()
		plt.close()
	return hst_data, log10_hst, x_km, y_km, pixel_km

def pack_simu_results(maps, radii, distances, counts, xedges, yedges, day_code):
	# Calculate centers for the main coordinate axes
	x_centers = (xedges[:-1] + xedges[1:]) / 2
	y_centers = (yedges[:-1] + yedges[1:]) / 2

	ds = xr.Dataset(
		data_vars={
			"irradiance": (["radius", "y", "x"], maps),
			"particle_count": (["radius"], counts),
			"center_distance": (["radius"], distances),
			# Explicitly store the edges
			"xedges": (["x_vertex"], xedges),
			"yedges": (["y_vertex"], yedges),
		},
		coords={
			"radius": radii,
			"x": x_centers,
			"y": y_centers,
		}
	)
	# Optional: Add metadata
	ds.irradiance.attrs['units'] = 'W m-2 um-1 sr-1'
	ds.radius.attrs['units'] = 'm'
	ds.xedges.attrs['units'] = 'm'
	ds.yedges.attrs['units'] = 'm'
	ds.attrs['day_code'] = day_code
	ds.attrs['time_snapshot_str'] = day_time_mapping[day_code]
	ds.attrs['date_created'] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

	return ds

def process_simu_intensity(simu_data_dir, RUN_NUMBERS, x_km, y_km, day_code):
	# Parameters
	m = 1.7 - 0.01j       # refractive index of particle
	lambda0 = 555.6e-9    # wavelength in vacuum (m)
	au = 1.495978707e11   # m
	pixel_arcsec = 0.04   # HST pixel size
	pixel_fov = np.deg2rad(pixel_arcsec / 3600)  # pixel field of view in rad

	# Bins of the image
	xedges = x_km * 1e3
	yedges = y_km * 1e3

	n_runs = len(RUN_NUMBERS)
	ny, nx = len(xedges) - 1, len(yedges) - 1
	
	# Pre-allocate NumPy arrays
	# irrad_maps: (n_runs, ny, nx) - optimized for vectorization
	irrad_maps = np.zeros((n_runs, ny, nx))
	d_away = np.zeros(n_runs)
	rlist = np.zeros(n_runs)
	Np_list = np.zeros(n_runs)

	# process every dataset
	for i, run_idx in enumerate(RUN_NUMBERS):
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

		# ===================== create 2D irradiance map =======================
		# 2D irradiance map
		h_map, _, _ = np.histogram2d(  # irradiance of each pixel (W m-2 um-1)
			x_proj, y_proj,        # x, y coordinates
			bins=[xedges, yedges],
			weights=E_radio,
			density=False  # Set True if you want normalized density
		)
		h_map = h_map.T

		# Consider solid angle of pixel to align the unit as HST data
		# and consider WFC3 F350LP filter
		E_filter = 2.7554e-8  # W m-2 um-1
		irrad_maps[i, :, :] = h_map * (E_filter/E_vega / pixel_fov**2) # W m-2 um-1 sr-1

		# Store scalars
		rlist[i] = radius_dust
		Np_list[i] = Np
		d_away[i] = np.linalg.norm(np.mean(r_dust, axis=0)) # mean distance to DSB
	
	return pack_simu_results(irrad_maps, rlist, d_away, Np_list, xedges, yedges, day_code)		


def load_weight_table(w_r_csv_path):
	data = np.genfromtxt(w_r_csv_path, delimiter=',', names=True)
	if data.size == 0:
		raise ValueError(f"No data found in {w_r_csv_path}")

	radius = np.atleast_1d(data['radius']).astype(float)
	weights = np.atleast_1d(data['weights']).astype(float)
	order = np.argsort(radius)
	return radius[order], weights[order]


def generate_piecewise_weights(
	radii,
	reference_radius,
	reference_weight,
	break_radius,
	kappa_small,
	kappa_large,
):
	radii = np.asarray(radii, dtype=float)
	if np.any(radii <= 0):
		raise ValueError("All radii must be positive.")
	if reference_radius <= 0 or break_radius <= 0:
		raise ValueError("reference_radius and break_radius must be positive.")

	weights = np.empty_like(radii, dtype=float)
	small_mask = radii <= break_radius
	weights[small_mask] = reference_weight * (radii[small_mask] / reference_radius) ** kappa_small

	weight_at_break = reference_weight * (break_radius / reference_radius) ** kappa_small
	weights[~small_mask] = weight_at_break * (radii[~small_mask] / break_radius) ** kappa_large
	return weights


def save_generated_weights(csv_path, radii, weights):
	array = np.column_stack((radii, weights))
	np.savetxt(
		csv_path,
		array,
		fmt='%.8e',
		delimiter=',',
		header='radius,weights',
		comments='',
	)
	print(f"Saved generated weights to {csv_path}", flush=True)


def synthesize_map(
	basismap_file,
	w_r_csv_path,
	generated_weights_csv_path,
	h5_output_path,
	kappa_small,
	kappa_large,
	break_radius_m,
):
	with xr.open_dataset(basismap_file) as ds:
		ds_sorted = ds.sortby('radius')
		maps = ds_sorted.irradiance.values
		radii = ds_sorted.radius.values.astype(float)

	ref_radii, ref_weights = load_weight_table(w_r_csv_path)
	generated_weights = generate_piecewise_weights(
		radii=radii,
		reference_radius=ref_radii[0],
		reference_weight=ref_weights[0],
		break_radius=break_radius_m,
		kappa_small=kappa_small,
		kappa_large=kappa_large,
	)
	save_generated_weights(generated_weights_csv_path, radii, generated_weights)

	synth_map = np.einsum('r,ryx->yx', generated_weights, maps)
	save_array_to_h5(h5_output_path, 'intensity', synth_map)
	return synth_map

def save_array_to_h5(file_path, data_name, data):
	with h5py.File(file_path, 'w') as f:
		f.create_dataset(
			data_name,
			data=data,
			compression='gzip',
			compression_opts=4,
		)
	print(f"{file_path} Save successful.", flush=True)


def main():
	day_code = "day_11.86"
	kappa_small = -1.5
	kappa_large = -2.7
	break_radius_mm = 3.0
	break_radius_m = break_radius_mm * 1e-3
	output_root_dir = "/Users/linfel/didymos/shortterm_anal/moreno_compare"

	run_configs = [
		{
			"start": 260,
			"stop": 380,
			"w_r_dir": "/Users/linfel/didymos/shortterm_anal/day_11.86_fabio_BldRm_NuclOn_CstAlbd_Lst2Optm/day_11.86_260-380_step1",
		},
		{
			"start": 260,
			"stop": 430,
			"w_r_dir": "/Users/linfel/didymos/shortterm_anal/day_11.86_fabio_BldRm_NuclOn_CstAlbd_Lst2Optm/day_11.86_260-430_step1",
		},
		{
			"start": 260,
			"stop": 480,
			"w_r_dir": "/Users/linfel/didymos/shortterm_anal/day_11.86_fabio_BldRm_NuclOn_CstAlbd_Lst2Optm/day_11.86_260-480_step1",
		},
	]

	hst_file = os.path.join("/Users/linfel/didymos/hst_raw_JianyangLi/", day_hstfile_mapping[day_code])
	simu_data_dir = f"/Users/linfel/didymos/data_high_shortterm_snapshot_data/{day_code}_bldrm_interp"
	os.makedirs(output_root_dir, exist_ok=True)

	for config in run_configs:
		start = config["start"]
		stop = config["stop"]
		w_r_dir = config["w_r_dir"]
		w_r_csv_path = os.path.join(w_r_dir, "w_r.csv")
		output_dir = os.path.join(output_root_dir, os.path.basename(w_r_dir))
		os.makedirs(output_dir, exist_ok=True)
		basismap_path = os.path.join(output_dir, f"basis_maps_{day_code}_{start}_{stop}.nc")
		generated_weights_csv_path = os.path.join(
			output_dir,
			f"w_r_piecewise_k1_{kappa_small:.1f}_k2_{kappa_large:.1f}_rb_{break_radius_mm:.1f}mm.csv",
		)
		h5_output_path = os.path.join(
			output_dir,
			f"I_piecewise_k1_{kappa_small:.1f}_k2_{kappa_large:.1f}_rb_{break_radius_mm:.1f}mm.h5",
		)

		if not os.path.exists(basismap_path):
			run_numbers = range(start, stop + 1)
			_, _, x_km, y_km, _ = process_hst(hst_file, day_code, output_dir, False)
			ds = process_simu_intensity(simu_data_dir, run_numbers, x_km, y_km, day_code)
			ds.to_netcdf(basismap_path, format="NETCDF4")
			print(f"Saved basis maps to {basismap_path}", flush=True)

		synthesize_map(
			basismap_file=basismap_path,
			w_r_csv_path=w_r_csv_path,
			generated_weights_csv_path=generated_weights_csv_path,
			h5_output_path=h5_output_path,
			kappa_small=kappa_small,
			kappa_large=kappa_large,
			break_radius_m=break_radius_m,
		)

if __name__ == "__main__":
	main()
