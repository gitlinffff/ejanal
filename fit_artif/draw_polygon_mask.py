import os
from coordinates import day_hstfile_mapping
from process_hst import load_h5_process, select_area_and_get_indices, plot_selected_region


if __name__ == "__main__":
	# Define day code and file paths
	day_code = 'day_64.44'
	FILEPATH_1 = ("/Users/linfel/didymos/test_tail_extraction/day_64.44_powerlaw_artificial_synthetic/"
              "day_64.44_370-500_step1/I_fit.h5")
	output_dir = f"/Users/linfel/didymos/test_tail_extraction"
	os.makedirs(output_dir, exist_ok=True)

	# Load and process Image 1 (This sets the primary coordinate system)
	log10_hst, extent, pixel_km, nx, ny = load_h5_process(FILEPATH_1, day_code, "intensity", output_dir)
	polygon_mask_1d, vertices = select_area_and_get_indices(log10_hst, extent, nx, ny,
	                                          mask_filepath=os.path.join(output_dir,
	                                          "clip_hst_NuclOn_1dmask.npy"))
	#plot_hst_image_with_selection(log10_hst, extent, vertices,  output_dir, day_code)
	plot_selected_region(log10_hst, polygon_mask_1d, extent, output_dir, day_code)
