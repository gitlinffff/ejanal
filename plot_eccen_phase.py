import os
import pickle
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

G = 6.6743e-11  # m^3 / kg s^2
M_SYSTEM = 5.5e11  # kg
MU = G * M_SYSTEM


def load_particle_data(filepath):
  """
  Loads particle data from a pickled file.
  """
  try:
    with open(filepath, 'rb') as f:
      data = pickle.load(f)
      return data
  except FileNotFoundError:
    print(f"Error: File not found at {filepath}")
    return None


def get_T0_vars(filepath):
  data = load_particle_data(filepath)
  if data is None:
    return None

  p_t = data['p_t'][0]

  # Extract dust states.
  dust_data = p_t[4:]
  r_dust = dust_data[:, 1:4]
  v_dust = dust_data[:, 4:7]

  # Distance from the system barycenter.
  dist = np.linalg.norm(r_dust, axis=1)

  # Eccentricity with respect to the Didymos system barycenter.
  r_norm = np.linalg.norm(r_dust, axis=1)[:, np.newaxis]
  h_vec = np.cross(r_dust, v_dust)
  e_vec = np.cross(v_dust, h_vec) / MU - r_dust / r_norm
  e = np.linalg.norm(e_vec, axis=1)

  df = pd.DataFrame({
      'ids': dust_data[:, 0].astype(np.int64),
      'e_dsb': e,
      'dist_dsb': dist / 1e3, # km
  })
  return df.set_index('ids')



def process_data(data_dir, run_idx, t0_df):
  filepath = os.path.join(data_dir, f"{run_idx:03d}_snapshots.pkl")
  data = load_particle_data(filepath)
  if data is None:
    return None

  current_ids = data['p_t'][0][4:, 0].astype(np.int64)
  filtered_df = t0_df.loc[t0_df.index.intersection(current_ids)]
  return filtered_df


def plot_e_dist_density(e_vals, dist_vals, title, out_path):
  plt.figure(figsize=(8, 5))

  dist_min, dist_max = 0.5, 2.0 # km
  e_min, e_max = 0.0, 10       # eccentricity
  bins = [300, 200]

  plt.hist2d(
      dist_vals,
      e_vals,
      bins=bins,
      range=[[dist_min, dist_max], [e_min, e_max]],
      cmap='viridis',
      norm=colors.LogNorm(),
  )

  plt.colorbar(label='Particle Density (log scale)')
  plt.xlabel('Distance (km)')
  plt.ylabel('Eccentricity')
  plt.title(title)
  plt.xlim(dist_min, dist_max)
  plt.ylim(e_min, e_max)
  plt.grid(True, alpha=0.2, color='white')
  plt.savefig(out_path, dpi=300, bbox_inches='tight')
  plt.close()


if __name__ == "__main__":
  OUTPUT_DIR = "/Users/linfel/didymos/shortterm_anal/day_11.86_bldrm"
  DATA_DIR = "/Users/linfel/didymos/data_high_shortterm_snapshot_data/day_11.86_bldrm"
  T0_FILE = "/Users/linfel/didymos/data_high_shortterm_snapshot_data/day_0/001_snapshots.pkl"
  os.makedirs(OUTPUT_DIR, exist_ok=True)

  t0_df = get_T0_vars(T0_FILE)
  df_filtered = process_data(DATA_DIR, 33, t0_df)

  plot_e_dist_density(
      t0_df['e_dsb'].values,
      t0_df['dist_dsb'].values,
      'Initial Eccentricity-Distance Distribution',
      os.path.join(OUTPUT_DIR, 'e_dist_density_initial.png'),
  )

  plot_e_dist_density(
      df_filtered['e_dsb'].values,
      df_filtered['dist_dsb'].values,
      'Initial Eccentricity-Distance Distribution (Filtered by Day 11.86 IDs)',
      os.path.join(OUTPUT_DIR, 'e_dist_density_day11_86_filtered.png'),
  )
