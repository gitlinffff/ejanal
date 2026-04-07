import numpy as np
import matplotlib.pyplot as plt

def generate_ejecta_velocities(n=10000, theta_deg=60.0, mu=0.2504, sigma=0.02):
    """Generates initial velocities based on the specified distribution."""
    theta = np.radians(theta_deg)
    phi = np.random.uniform(0, 2 * np.pi, n)
    v_mag = np.random.normal(mu, sigma, n)
    
    # Velocity direction vector components
    vx = v_mag * np.sin(theta) * np.cos(phi)
    vy = v_mag * -np.cos(theta)
    vz = v_mag * np.sin(theta) * np.sin(phi)
    
    return np.stack([vx, vy, vz], axis=1)

def plot_velocity_density(V, srp_dir=np.array([1, 0, 0])):
    """Decomposes velocity and plots the 2D density distribution."""
    n_hat = srp_dir / np.linalg.norm(srp_dir) # Unit vector for SRP
    
    # Decompose into Parallel and Perpendicular components
    v_para = np.dot(V, n_hat)
    v_perp = np.linalg.norm(V - np.outer(v_para, n_hat), axis=1)
    
    # Plotting
    plt.figure(figsize=(8, 6), dpi=100)
    plt.hist2d(v_para, v_perp, bins=100, cmap='turbo')
    plt.colorbar(label='Particle Count')
    plt.xlabel(r'$v_{parallel}$ (m/s)')
    plt.ylabel(r'$v_{perpendicular}$ (m/s)')
    plt.title('Ejecta Velocity Density (Relative to SRP Direction)')
    plt.axis('equal') # Maintain physical scaling
    plt.grid(alpha=0.3)
    plt.savefig('velocity_distribution.png')
    plt.show()

# 1. Generate 10,000 particles
V_initial = generate_ejecta_velocities(n=10000)

# 2. Decompose and Plot (Example SRP direction along [1, 0, 0])
plot_velocity_density(V_initial, srp_dir=np.array([1, 0, 0]))
