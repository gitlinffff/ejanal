import argparse
import math
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
#import miepython as mie
import numpy as np

import radius_config as radius_cfg


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from coordinates import position_dict, r_sky_north  # noqa: E402


REFRACTIVE_INDEX = 1.7 - 0.01j
WAVELENGTH_M = 555.6e-9
AU_M = 1.495978707e11
E_VEGA = 3.44e-8
E_FILTER = 2.7554e-8
PIXEL_ARCSEC = 0.04  # HET pixel size
LOG_EPS = 1e-20

EXTENT = 600e3   # 432e3
DEFAULT_X_BINS_M = np.linspace(-EXTENT, EXTENT, 2001)
DEFAULT_Y_BINS_M = np.linspace(-EXTENT, EXTENT, 2001)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Produce a synthetic HST-plane image from one extracted particle "
            "snapshot with Fabio compensation factors applied per size bin."
        )
    )
    parser.add_argument("snapshot", type=Path, help="Path to day_XX_snapshots.pkl")
    parser.add_argument("--particle-groups", type=Path,
                        help="ID/group NPZ exported by orbit_analysis2.py for this simulation.")
    parser.add_argument("--groups-only", action="store_true",
                        help="Only plot the group-colored particle positions; skip brightness synthesis.")
    parser.add_argument("--groups-alpha", type=float, default=0.05,
                        help="Particle opacity in the group plot, from 0 to 1 (default: 0.5).")
    parser.add_argument(
        "--day-code",
        default=None,
        help="Day code used by coordinates.py, for example day_11.86. "
        "If omitted, infer it from the snapshot filename.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for figures and arrays. Defaults to <snapshot_dir>/synthetic_hst.",
    )
    parser.add_argument(
        "--num-radius-sets",
        type=int,
        default=radius_cfg.NUM_RADIUS_SETS,
        help="Number of logarithmic radius sets.",
    )
    parser.add_argument(
        "--bins-per-radius-set",
        type=int,
        default=radius_cfg.BINS_PER_RADIUS_SET,
        help="Number of uniform bins inside each radius set.",
    )
    parser.add_argument(
        "--rho",
        type=float,
        default=3000.0,
        help="Particle bulk density in kg m^-3 for Fabio compensation factors.",
    )
    parser.add_argument(
        "--mass-kg",
        type=float,
        default=3.0e7,
        help="Total ejecta mass in kg for Fabio compensation factors.",
    )
    parser.add_argument(
        "--power-law-a",
        type=float,
        default=2.4,
        help="Power-law slope used by Fabio compensation factors.",
    )
    parser.add_argument(
        "--vmin-log",
        type=float,
        default=-6.0,
        help="Lower plotting limit in log10 irradiance.",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.groups_alpha <= 1:
        parser.error("--groups-alpha must be between 0 and 1")
    if args.groups_only and args.particle_groups is None:
        parser.error("--groups-only requires --particle-groups")
    if args.num_radius_sets <= 0:
        parser.error("--num-radius-sets must be positive")
    if args.bins_per_radius_set <= 0:
        parser.error("--bins-per-radius-set must be positive")
    return args

"""
Usage:

python synthesize_snapshot_hst.py \
  /Users/linfel/didymos/conegen/fabio_cone_exp4_orient_revised/run_fabio_vsd19/day_5.70_snapshots.pkl \
  --day-code day_5.70 \
  --particle-groups /Users/linfel/didymos/conegen/fabio_cone_exp4_orient_revised/run_fabio_vsd19/analysis_outputs/particle_groups/02_day_0.34_snapshots_particle_groups.npz \
  --output-dir /Users/linfel/didymos/conegen/fabio_cone_exp4_orient_revised/run_fabio_vsd19/synthetic_hst_2/day_5.70_groupby_day0.34
"""


def infer_day_code(snapshot_path):
    stem = snapshot_path.stem
    if stem.startswith("day_") and stem.endswith("_snapshots"):
        return stem[: -len("_snapshots")]
    raise ValueError(
        "Could not infer day code from snapshot filename. Pass --day-code explicitly."
    )


def load_snapshot(snapshot_path):
    with snapshot_path.open("rb") as handle:
        data = pickle.load(handle)

    p_t = np.asarray(data["p_t"][0], dtype=float)
    np.asarray(data["Np"][0], dtype=float)
    np.asarray(data["day"][0], dtype=float)

    if p_t.ndim != 2 or p_t.shape[1] not in (7, 8):
        raise ValueError(f"Unexpected p_t shape: {p_t.shape}")
    if p_t.shape[0] < 5:
        raise ValueError("Snapshot does not contain the expected 4 massive bodies plus dust.")

    if p_t.shape[1] == 7:
        # Same-size snapshots store grain radius separately rather than in column 7.
        radii = np.broadcast_to(np.asarray(data["radius_dust"], float), (len(p_t)-4,))
        p_t = np.column_stack((p_t, np.r_[np.zeros(4), radii]))

    dust = p_t[4:]
    if dust.size == 0:
        raise ValueError("Snapshot contains no dust particles.")

    radii = extract_radii(dust)
    return p_t, dust, radii


def extract_radii(dust):
    radii = np.asarray(dust[:, 7], dtype=float)
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0):
        raise ValueError("Dust particle radii in p_t[:, 7] must be finite and positive.")
    return radii


def match_particle_groups(particle_ids, group_path):
    """Join reference labels by ID, allowing later snapshots to reorder/remove dust.

    IDs may repeat between simulations: always supply the archive from the
    same run. Missing or duplicate IDs raise errors instead of miscoloring dust.
    """
    with np.load(group_path, allow_pickle=False) as archive:
        if archive["schema_version"].item() != 1:
            raise ValueError("Unsupported particle-group schema version")
        ids = archive["particle_ids"]
        groups = archive["group"]
        names, colors = archive["group_names"], archive["group_colors"]
    target = np.asarray(particle_ids)
    for values in (ids, target):
        if (values.ndim != 1 or not np.isfinite(values).all()
                or np.any(values != np.floor(values)) or np.any(abs(values) >= 2**63)
                or len(np.unique(values)) != len(values)):
            raise ValueError("Particle IDs must be unique finite int64 integers")
    if (groups.shape != ids.shape or not np.isin(groups, [0, 1]).all()
            or names.shape != (2,) or colors.shape != (2,)):
        raise ValueError("Invalid particle-group labels or metadata")
    order = np.argsort(ids)
    index = np.searchsorted(ids[order], target)
    found = index < len(ids)
    found[found] &= ids[order[index[found]]] == target[found]
    if not found.all():
        raise ValueError(f"Group file is missing {np.count_nonzero(~found)} snapshot particle IDs")
    return groups[order[index]].astype(np.uint8), names, colors


def plot_particle_groups(x_proj, y_proj, groups, colors, output_path, day_code, alpha=0.5):
    """Categorical HST-plane positions, using the phase diagram's group colors."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True,
                             layout="constrained")
    labels = (r"$q_0\leq r_c$", r"$q_0>r_c$")
    for ax, codes, title in zip(axes, ((0, 1), (0,), (1,)),
                                ("Both groups", *labels)):
        for code in codes:
            mask = groups == code
            ax.scatter(x_proj[mask]/1e3, y_proj[mask]/1e3, s=1, color=colors[code],
                       alpha=alpha, rasterized=True, label=f"{labels[code]}: {mask.sum():,}")
        ax.set(xlim=DEFAULT_X_BINS_M[[0, -1]]/1e3,
               ylim=DEFAULT_Y_BINS_M[[0, -1]]/1e3, xlabel="X [km]", title=title)
        ax.set_aspect("equal")
        ax.legend(markerscale=5)
    axes[0].set_ylabel("Y [km]")
    fig.suptitle(f"Reference periapsis groups ({day_code})")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def project_to_hst_plane(p_t):
    r_earth = p_t[3, 1:4]
    r_dust = p_t[4:, 1:4]

    l1 = np.cross(r_sky_north, r_earth)
    l2 = np.cross(r_earth, l1)
    l1 = l1 / np.linalg.norm(l1)
    l2 = l2 / np.linalg.norm(l2)

    x_proj = r_dust @ l1
    y_proj = r_dust @ l2
    return x_proj, y_proj


def compute_particle_irradiance(p_t, radii):
    r_sun = p_t[2, 1:4]
    r_earth = p_t[3, 1:4]
    r_dust = p_t[4:, 1:4]

    r_dust2earth = r_earth - r_dust
    r_dust2sun = r_sun - r_dust
    d_pc = np.linalg.norm(r_dust2earth, axis=1)
    d_ps = np.linalg.norm(r_dust2sun, axis=1)

    size_parameter = 2.0 * np.pi * radii / WAVELENGTH_M
    #qext, qsca, _, _ = mie.efficiencies_mx(REFRACTIVE_INDEX, size_parameter)
    #omega = np.divide(qsca, qext, out=np.zeros_like(qsca, dtype=float), where=qext > 0)
    #omega = np.clip(omega, 1e-30, None)
    omega = 0.15

    cos_alpha = np.einsum("ij,ij->i", r_dust2sun, r_dust2earth) / (d_pc * d_ps)
    alpha = np.degrees(np.arccos(np.clip(cos_alpha, -1.0, 1.0)))

    m_10 = 5.0 * np.log10(1329.0 / (2.0e-3 * radii * np.sqrt(omega)))
    vm = m_10 + 5.0 * np.log10(d_pc * d_ps / AU_M**2) + 0.013 * alpha
    e_radio = E_VEGA * 10.0 ** ((0.03 - vm) / 2.5)

    pixel_fov = np.deg2rad(PIXEL_ARCSEC / 3600)
    return e_radio * (E_FILTER / E_VEGA) / pixel_fov**2


def build_size_bins(radii_m, radius_bin_edges_m):
    radius_bin_edges_m = np.asarray(radius_bin_edges_m, dtype=float)
    num_bins = len(radius_bin_edges_m) - 1
    bin_centers = 0.5 * (radius_bin_edges_m[:-1] + radius_bin_edges_m[1:])

    bin_index = np.digitize(radii_m, radius_bin_edges_m, right=False) - 1
    max_index = num_bins - 1
    on_upper_edge = np.isclose(
        radii_m, radius_bin_edges_m[-1], rtol=0.0,
        atol=radius_bin_edges_m[-1] * 1e-12,
    )
    bin_index[on_upper_edge] = max_index

    in_range = (
        (radii_m >= radius_bin_edges_m[0])
        & (radii_m <= radius_bin_edges_m[-1])
        & (bin_index >= 0)
        & (bin_index <= max_index)
    )
    counts = np.bincount(bin_index[in_range], minlength=num_bins)
    return radius_bin_edges_m, bin_centers, bin_index, in_range, counts


def get_compensation_factors(radius_edges, particle_counts, rho=3000.0, M_kg=3e7, a=2.4):
    radius_edges = np.asarray(radius_edges, dtype=float)
    particle_counts = np.asarray(particle_counts, dtype=float)

    if radius_edges.ndim != 1 or particle_counts.ndim != 1:
        raise ValueError("radius_edges and particle_counts must be 1D arrays.")
    if len(radius_edges) != len(particle_counts) + 1:
        raise ValueError("radius_edges must have exactly one more element than particle_counts.")
    if len(particle_counts) == 0:
        raise ValueError("At least one radius bin is required.")
    if not np.all(np.isfinite(radius_edges)) or np.any(radius_edges <= 0):
        raise ValueError("radius_edges must contain finite positive values.")
    if np.any(np.diff(radius_edges) <= 0):
        raise ValueError("radius_edges must be strictly increasing.")
    if not np.all(np.isfinite(particle_counts)) or np.any(particle_counts < 0):
        raise ValueError("particle_counts must contain finite non-negative values.")

    radius_min = radius_edges[0]
    radius_max = radius_edges[-1]

    number_fraction = (radius_edges[1:] ** (1.0 - a) - radius_edges[:-1] ** (1.0 - a)) / (
        radius_max ** (1.0 - a) - radius_min ** (1.0 - a)
    )
    sum_term = np.sum(
        number_fraction
        * (radius_edges[1:] ** 2 + radius_edges[:-1] ** 2)
        * (radius_edges[1:] + radius_edges[:-1])
    )
    total_theoretical_count = (3.0 * M_kg) / (rho * np.pi * sum_term)

    compensation_factors = np.divide(
        total_theoretical_count * number_fraction,
        particle_counts,
        out=np.zeros_like(number_fraction, dtype=float),
        where=particle_counts > 0,
    )
    return compensation_factors, radius_edges


def histogram_bin_maps(x_proj, y_proj, particle_irradiance, xedges, yedges, bin_index, in_range, num_bins):
    ny = len(yedges) - 1
    nx = len(xedges) - 1
    raw_maps = np.zeros((num_bins, ny, nx), dtype=float)

    for idx in range(num_bins):
        mask = in_range & (bin_index == idx)
        if not np.any(mask):
            continue

        h_map, _, _ = np.histogram2d(
            x_proj[mask],
            y_proj[mask],
            bins=[xedges, yedges],
            weights=particle_irradiance[mask],
            density=False,
        )
        raw_maps[idx] = h_map.T

    return raw_maps


def save_summary(output_dir, bin_edges, counts, k_factors, raw_maps, weighted_maps):
    csv_path = output_dir / "bin_summary.csv"
    with csv_path.open("w", encoding="ascii") as handle:
        handle.write(
            "bin_index,radius_min_m,radius_max_m,radius_center_m,particle_count,"
            "compensation_factor,raw_irradiance_sum,weighted_irradiance_sum\n"
        )
        centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        for idx in range(len(counts)):
            handle.write(
                f"{idx},"
                f"{bin_edges[idx]:.9e},"
                f"{bin_edges[idx + 1]:.9e},"
                f"{centers[idx]:.9e},"
                f"{int(counts[idx])},"
                f"{k_factors[idx]:.9e},"
                f"{raw_maps[idx].sum():.9e},"
                f"{weighted_maps[idx].sum():.9e}\n"
            )


def plot_map(image, xedges_km, yedges_km, output_path, title, vmin_log):
	fig, ax = plt.subplots(figsize=(8, 8))
	plot_data = np.log10(image + LOG_EPS)
	mesh = ax.pcolormesh(
		xedges_km,
		yedges_km,
		plot_data,
		cmap="cividis",
		shading="auto",
		vmin=vmin_log,
		vmax=np.nanmax(plot_data),
#		vmax=-1,
	)
	cbar = fig.colorbar(mesh, orientation="horizontal", pad=0.1, shrink=0.6, aspect=30)
	cbar.set_label(r"$\log_{10}$(Brightness) [$W\,m^{-2}\,\mu m^{-1}\,sr^{-1}$]")
	ax.set(xlabel="Projected X [km]", ylabel="Projected Y [km]", title=title, aspect="equal")
	ax.grid(True, ls="--", lw=0.1, color="red", alpha=0.7)
	fig.tight_layout()
	fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
	plt.close(fig)


def plot_bin_panels(weighted_maps, xedges_km, yedges_km, bin_edges, counts, k_factors, output_path, vmin_log):
    n_bins = weighted_maps.shape[0]
    ncols = 2
    nrows = math.ceil(n_bins / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.8 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    vmax = np.nanmax(np.log10(weighted_maps + LOG_EPS))
    for idx, ax in enumerate(axes):
        if idx >= n_bins:
            ax.axis("off")
            continue

        panel = np.log10(weighted_maps[idx] + LOG_EPS)
        mesh = ax.pcolormesh(
            xedges_km,
            yedges_km,
            panel,
            cmap="cividis",
            shading="auto",
            vmin=vmin_log,
            vmax=vmax,
        )
        ax.set_aspect("equal")
        ax.set_xlabel("X [km]")
        ax.set_ylabel("Y [km]")
        ax.set_title(
            f"Bin {idx}: [{bin_edges[idx]:.2e}, {bin_edges[idx + 1]:.2e}] m\n"
            f"N={counts[idx]}, k={k_factors[idx]:.2e}"
        )

    cbar = fig.colorbar(mesh, ax=axes.tolist(), orientation="horizontal", shrink=0.8, aspect=35)
    cbar.set_label(r"$\log_{10}$(Weighted Brightness) [$W\,m^{-2}\,\mu m^{-1}\,sr^{-1}$]")
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)

    snapshot_path = args.snapshot.expanduser().resolve()
    if not snapshot_path.exists():
        raise FileNotFoundError(snapshot_path)

    day_code = args.day_code or (snapshot_path.stem if args.groups_only
                                 else infer_day_code(snapshot_path))
    if not args.groups_only and (day_code not in position_dict["Didy_sys_bary"]
                                or day_code not in position_dict["Hubble"]):
        raise KeyError(f"Day code {day_code} is not available in coordinates.py")

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = snapshot_path.parent / "synthetic_hst"
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    p_t, _, radii = load_snapshot(snapshot_path)
    xedges = DEFAULT_X_BINS_M.copy()
    yedges = DEFAULT_Y_BINS_M.copy()
    xedges_km = xedges / 1e3
    yedges_km = yedges / 1e3

    x_proj, y_proj = project_to_hst_plane(p_t)
    if args.particle_groups is not None:
        groups, names, colors = match_particle_groups(p_t[4:, 0], args.particle_groups)
        plot_particle_groups(x_proj, y_proj, groups, colors,
                             output_dir / "synthetic_snapshot_groups.png", day_code,
                             alpha=args.groups_alpha)
        np.savez_compressed(output_dir / "particle_groups_hst.npz",
                            particle_ids=p_t[4:, 0].astype(np.int64), group=groups,
                            group_names=names, group_colors=colors,
                            x_proj_m=x_proj, y_proj_m=y_proj,
                            source_groups=str(args.particle_groups.expanduser().resolve()))
        print(f"Group-colored view: {output_dir / 'synthetic_snapshot_groups.png'}")
    if args.groups_only:
        return
    particle_irradiance = compute_particle_irradiance(p_t, radii)
    bin_edges, bin_centers, bin_index, in_range, counts = build_size_bins(
        radii,
        radius_cfg.radius_bin_edges_m(
            num_radius_sets=args.num_radius_sets,
            bins_per_radius_set=args.bins_per_radius_set,
        ),
    )
    num_bins = len(counts)
    k_factors, _ = get_compensation_factors(
        bin_edges,
        counts,
        rho=args.rho,
        M_kg=args.mass_kg,
        a=args.power_law_a,
    )

    raw_maps = histogram_bin_maps(
        x_proj,
        y_proj,
        particle_irradiance,
        xedges,
        yedges,
        bin_index,
        in_range,
        num_bins,
    )
    weighted_maps = raw_maps * k_factors[:, None, None]
    total_weighted_map = weighted_maps.sum(axis=0)

    np.savez_compressed(
        output_dir / "synthetic_snapshot_outputs.npz",
        xedges_m=xedges,
        yedges_m=yedges,
        bin_edges_m=bin_edges,
        bin_centers_m=bin_centers,
        particle_counts=counts,
        compensation_factors=k_factors,
        raw_irradiance_maps=raw_maps,
        weighted_irradiance_maps=weighted_maps,
        total_weighted_irradiance_map=total_weighted_map,
    )
    save_summary(output_dir, bin_edges, counts, k_factors, raw_maps, weighted_maps)

    plot_map(
        total_weighted_map,
        xedges_km,
        yedges_km,
        output_dir / "synthetic_snapshot_total.png",
        f"Synthetic HST View ({day_code})",
        args.vmin_log,
    )
#    plot_bin_panels(
#        weighted_maps,
#        xedges_km,
#        yedges_km,
#        bin_edges,
#        counts,
#        k_factors,
#        output_dir / "synthetic_snapshot_bins.png",
#        args.vmin_log,
#    )

    print(f"Snapshot: {snapshot_path}")
    print(f"Day code: {day_code}")
    print(f"Output directory: {output_dir}")
    print(f"Image extent X [km]: {xedges_km[0]:.1f} to {xedges_km[-1]:.1f}")
    print(f"Image extent Y [km]: {yedges_km[0]:.1f} to {yedges_km[-1]:.1f}")
    print(f"Particles in requested size range: {int(np.sum(in_range))} / {len(radii)}")
    print(f"Total weighted irradiance: {total_weighted_map.sum():.6e}")


if __name__ == "__main__":
    main()
