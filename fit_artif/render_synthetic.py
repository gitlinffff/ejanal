import os
import numpy as np
import matplotlib.pyplot as plt
from coordinates import position_dict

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

def get_hubble_pixel_km(day_code):
	"""
	get the Hubble pixel size at the target's location.
	"""
	# Calculate target distance
	r_Didy_sys_bary = position_dict['Didy_sys_bary'][day_code] # Sun Body Center frame
	r_Hubble = position_dict['Hubble'][day_code]
	target_distance = np.linalg.norm(r_Didy_sys_bary - r_Hubble)  # km

	# Hubble pixel size
	pixel_arcsec = 0.04
	range_km = target_distance
	pixel_fov = np.deg2rad(pixel_arcsec / 3600)  # pixel field of view in rad
	pixel_km = 2 * range_km * np.tan(pixel_fov/2)

	return pixel_km

def plot_fitted_image(I_fit, pixel_km, vmin, output_dir):
	# Create meshgrid for bin edges
	ny, nx = I_fit.shape
	x_km = np.arange(nx+1) * pixel_km
	y_km = np.arange(ny+1) * pixel_km
	x_km = x_km - x_km[-1]/2
	y_km = y_km - y_km[-1]/2
	X, Y = np.meshgrid(x_km, y_km)   # km

	# Plot pcolormesh
	plt.figure(figsize=(8, 8))

	log10_fit = np.log10(I_fit + 1e-20)
	pc = plt.pcolormesh(X, Y, log10_fit, cmap='cividis', shading='auto', vmin=vmin, vmax=-2)#np.nanmax(log10_fit))

	plt.xlabel('Projected X [km]')
	plt.ylabel('Projected Y [km]')
	plt.title('Intensity Fitting on View Plane')
	plt.grid(True, linestyle='--', linewidth=0.1, color='red', alpha=0.7)
	plt.gca().set_aspect('equal', adjustable='box')

	# Colorbar
	cbar = plt.colorbar(pc, orientation='horizontal', pad=0.07, shrink=0.6, aspect=30)
	cbar.set_label(r'$\log_{10}$(Brightness) [$W m^{-2} \mu m^{-1} sr^{-1}$]')

	plt.tight_layout()
	output_name = os.path.join(output_dir, f"fitted_image_vmin{vmin}.png")
	plt.savefig(output_name, dpi=300, bbox_inches='tight', pad_inches=0.1)
	#plt.show()
	plt.close()


def main():
	day_code = "day_14.91"
	wdir ="/Users/linfel/didymos/shortterm_anal/day_14.91_fabio_BldRm_NuclOn_CstAlbd_Lst2Optm/day_14.91_270-490_step1"
	pixel_km = get_hubble_pixel_km(day_code)
	I_fit = load_array_from_h5(os.path.join(wdir, 'I_fit.h5'), 'intensity')

	vmin = [-8,-7,-6,-5,-4,-3]
	for value in vmin:
		plot_fitted_image(I_fit, pixel_km, value, wdir)


if __name__ == "__main__":
	main()
