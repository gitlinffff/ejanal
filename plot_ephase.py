
G = 6.6743e-11    # m^3 / kg s^2
M_SYSTEM = 5.5e11 # kg
MU = G * M_SYSTEM

def load_particle_data(filepath):
  """
  Loads particle data (ID, position) and radius from a pickled file.
  """
  try:
    with open(filepath, 'rb') as f:
      data = pickle.load(f); return data
  except FileNotFoundError:
    print(f"Error: File not found at {file_path}"); return None


def get_T0_vars(filepath):
  data = load_particle_data(filepath)
  p_t = data['p_t'][0]

  # Extract states
  dust_data = p_t[4:]

  # Raw vectors
	r_dust = dust_data[:, 1:4]
	v_dust = dust_data[:, 4:7]

	# distance
	dist = np.linalg.norm(r_dust, axis=1)

	# Calculate eccentricity vector
	h_vec = np.cross(r_dust, v_dust)
	e_vec = np.cross(v_dust, h_vec) / MU - r_dust / np.linalg.norm(r_dust, axis=1)
	e = np.linalg.norm(e_vec, axis=1)

  # Create DataFrame: using dict to handle 2D arrays (N, 2) properly
  df = pd.DataFrame({
      'ids': dust_data[:, 0].astype(np.int64),
      'e_dsb': e,
      'dist_dsb': dist,
  })
  return df.set_index('ids')

def process_data(data_dir, run_idx, t0_df):
	filepath = os.path.join(data_dir, f"{run_idx:03d}_snapshots.pkl")
	data = load_particle_data(filepath)
	if not data: return None

	current_ids = data['p_t'][0][4:, 0].astype(np.int64)
	filtered_df = t0_df.loc[t0_df.index.intersection(current_ids)]

	return filtered_df

def plot_e_dist_density(v_para, v_perp, speeds, s_bound, title, out_path, xlabel):
	plt.figure(figsize=(8, 5))
	lim = 0.5
	resolution = 0.001 # m/s per bin
	nx = int((2 * lim) / resolution); ny = int(lim / resolution)

	# Create the 2D Histogram (Density Map)
	plt.hist2d(v_para, v_perp, bins=[nx,ny], range=[[-lim, lim], [0, lim]],
						 cmap='viridis', norm=colors.LogNorm())

	# Overlay the speed boundary as a visual guide (a quarter circle)
	theta = np.linspace(0, np.pi, 100)
	plt.plot(s_bound * np.cos(theta), s_bound * np.sin(theta),
					 color='red', linestyle='--', lw=1, label=f'Threshold: {s_bound} m/s')

	plt.colorbar(label='Particle Density (log scale)')
	plt.axvline(0, color='white', lw=0.8, ls='--', alpha=0.5)
	plt.xlabel(f'{xlabel} (m/s)')
	plt.ylabel('$v_{\perp}$ (m/s)')
	plt.title(title)
	plt.legend(loc='upper right')
	plt.gca().set_aspect('equal', adjustable='box')
	plt.grid(True, alpha=0.2, color='white')
	plt.savefig(out_path, dpi=300, bbox_inches='tight')
	plt.close()
