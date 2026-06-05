import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
import json
from matplotlib.path import Path
from coordinates import position_dict

def load_h5_process(file_path, day_code, data_name, output_dir):
  with h5py.File(file_path, 'r') as f:
    # Access the dataset by its name
    dset = f[data_name]
    # Read the entire dataset into a NumPy array in memory
    loaded_data = dset[:]

  # clean data, set background to 1e-20, and logarithmic brightness scale
  loaded_data[loaded_data < 0] = 0
  loaded_data[np.isnan(loaded_data)] = 0
  log10_data = np.log10(loaded_data + 1e-20)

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

  # Determine the extent of the image for correct plotting
  x_min, x_max = x_km.min(), x_km.max()
  y_min, y_max = y_km.min(), y_km.max()
  extent = [x_min, x_max, y_min, y_max]

  return log10_data, extent, pixel_km, nx, ny


def select_area_and_get_indices(image_array, extent, nx, ny, mask_filepath=None):
	"""
	1. Prompts the user to draw a polygon on the displayed image (if mask not loaded).
	2. Calculates and returns a 1D boolean mask for pixels inside the polygon.
	3. Optionally saves/loads the boolean mask to/from a .npy file.

	Args:
			image_array (np.ndarray): The 2D image data array (e.g., log10_hst).
			extent (list): [xmin, xmax, ymin, ymax] in km.
			nx (int): Number of columns (x-dimension size) in the array.
			ny (int): Number of rows (y-dimension size) in the array.
			mask_filepath (str, optional): Path to save/load the 1D boolean mask.

	Returns:
			np.ndarray: A 1D boolean mask (size nx*ny) where True indicates the pixel is inside the polygon.
			list: The list of (x_km, y_km) vertices used to create the mask (for plotting).
	"""
	
	# --- Load Mask from File ---
	if mask_filepath and os.path.exists(mask_filepath):
		try:
			# Load the 1D boolean mask
			polygon_mask_1d = np.load(mask_filepath)
			print(f"Loaded 1D boolean mask from {mask_filepath}")
			# We don't have the vertices, so we return an empty list for plotting
			return polygon_mask_1d, [] 
		except Exception as e:
			print(f"Error loading mask file: {e}. Proceeding with interactive selection.")

	# --- Interactive Drawing (If mask not loaded) ---
	# (The plotting and ginput logic remains the same as before to get vertices_km)
	
	# ... [Interactive drawing logic to get vertices_km, requires figure setup] ...
	# Placeholder for brevity, assume vertices_km is obtained interactively
	
	# --- Start Interactive Drawing ---
	fig, ax = plt.subplots(figsize=(12, 12))
	ax.imshow(image_array, origin='lower', cmap='cividis', vmin=-8, vmax=-2, extent=extent)
	ax.set_xlim(-5000, ); ax.set_ylim(-4000, 3000)
	ax.set_title('Click to define polygon vertices. Press Enter when finished.')
	plt.show(block=False) 
	
	print("Click to define vertices. Press Enter (or double-click) to complete the polygon.")
	try:
		vertices_km = plt.ginput(n=-1, timeout=180, mouse_add=1, mouse_pop=3, mouse_stop=2)
		plt.close(fig)
	except RuntimeError:
		print("Selection timed out or window closed.")
		plt.close(fig)
		return np.array([]), []

	if len(vertices_km) < 3:
		print("Requires at least 3 points to form a polygon.")
		return np.array([]), []
	# --- End Interactive Drawing ---

	x_min, x_max, y_min, y_max = extent
	
	# --- 2. Convert km vertices to pixel indices ---
	x_range, y_range = x_max - x_min, y_max - y_min
	vertices_pix = []
	for x_km, y_km in vertices_km:
		x_pix = (x_km - x_min) * (nx / x_range)
		y_pix = (y_km - y_min) * (ny / y_range)
		vertices_pix.append((x_pix, y_pix))

	# --- 3. Identify Pixels Inside the Polygon and Flatten ---
	y_indices, x_indices = np.mgrid[0:ny, 0:nx]
	all_pixels = np.vstack((x_indices.ravel(), y_indices.ravel())).T # (N*M, 2) array of (col, row)
	
	polygon_path = Path(vertices_pix)
	polygon_mask_1d = polygon_path.contains_points(all_pixels) # This is the 1D boolean mask

	# --- 4. Save the Mask ---
	if mask_filepath:
		np.save(mask_filepath, polygon_mask_1d)
		print(f"1D boolean mask saved to {mask_filepath}")

	return polygon_mask_1d, vertices_km




def plot_selected_region(log10_hst, polygon_mask_1d, extent, output_dir, day_code):
    """
    Plots only the selected region of the HST image using the boolean mask,
    against a transparent background.

    Args:
        log10_hst (np.ndarray): 2D array of log10(Pixel Value) (shape: ny, nx).
        polygon_mask_1d (np.ndarray): 1D boolean mask (size ny*nx) for the selected area.
        extent (list): [xmin, xmax, ymin, ymax] in km for image scaling.
        utc_mid (str): Date/time string for the plot title.
        output_dir (str): Directory to save the output file.
        day_code (str): Code for the filename.
    """
    ny, nx = log10_hst.shape
    
    # 1. Reshape the 1D mask back to 2D
    # The mask is True for selected pixels.
    polygon_mask_2d = polygon_mask_1d.reshape(ny, nx)

    # 2. Create the masked data array
    # We create a copy of the original data.
    masked_data = log10_hst.copy()
    
    # The inverse mask (logical NOT) selects the *unwanted* pixels.
    inverse_mask = ~polygon_mask_2d
    
    # Set all unwanted pixels to NaN (which makes them transparent in Matplotlib)
    masked_data[inverse_mask] = np.nan
    
    # 3. Setup Plot
    plt.figure(figsize=(8, 8))
    ax = plt.gca()

    # Create coordinate arrays for pcolormesh edges
    x_min, x_max, y_min, y_max = extent
    x_km_edges = np.linspace(x_min, x_max, nx + 1)
    y_km_edges = np.linspace(y_min, y_max, ny + 1)
    X, Y = np.meshgrid(x_km_edges, y_km_edges)

    # 4. Plot the Masked Data
    # Use the original vmin/vmax for consistent color scale
    pc = ax.pcolormesh(
        X, Y, masked_data, 
        cmap='cividis', 
        shading='auto', 
        vmin=-8, # Using the typical dim limit from your previous code
        vmax=np.nanmax(log10_hst) # Max value from the original data
    )

    # 5. Final Plot Formatting
    cbar = plt.colorbar(pc, orientation='horizontal', pad=0.1, shrink=0.8, aspect=30)
    cbar.set_label(r'$\log_{10}$(Pixel Value)')

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('X Distance (km)')
    ax.set_ylabel('Y Distance (km)')
    ax.set_title(f'HST Image Selection on ')
    
    # Set the background color to be explicit (e.g., white or black)
    ax.set_facecolor('black') 
    
    plt.tight_layout()

    # 6. Save and Close
    filename = os.path.join(output_dir, f'hst_image_{day_code}_selected_region.png')
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    print(f"Plot of selected region saved to: {filename}")
    plt.close()
