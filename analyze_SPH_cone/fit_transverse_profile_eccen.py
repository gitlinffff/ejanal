#!/usr/bin/env python3
"""Fit tail-aligned HST profiles with nonnegative size-by-initial-eccentricity weights.

Run all epochs: python fit_transverse_profile_eccen.py
Run one epoch:  python fit_transverse_profile_eccen.py --days 78.65
Outputs default to longterm_anal/transverse_profile_eccen. Reruns reuse validated
sparse radiometric maps; --skip-final-images is useful for fitting experiments.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse
from scipy.optimize import lsq_linear, nnls

import fit_transverse_profile as template
import fit_transverse_spreading as common

sys.path.insert(0, str(common.EJANAL))
from plot_t0vars_distri import get_T0_vars, MU

ROOT = common.ROOT
EPOCH_RANGES = {"78.65": (370, 500), "64.44": (370, 500),
                "83.77": (360, 500), "131.29": (345, 500)}
CALIBRATION = (2.7554e-8 / 3.44e-8) / np.radians(0.04 / 3600.0)**2


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_stamp(path):
    path = Path(path).resolve()
    return [str(path), path.stat().st_size, path.stat().st_mtime_ns]


def eccentricity_bins(ids, eccentricity, count):
    """Split at e=1, then quantile-bin each population; e=1 belongs to the low group."""
    ids, eccentricity = np.asarray(ids), np.asarray(eccentricity)
    if count < 3 or len(np.unique(ids)) != len(ids):
        raise ValueError("Need at least three bins and unique initial particle IDs")
    if np.any(~np.isfinite(eccentricity)) or np.any(eccentricity < 0):
        raise ValueError("Initial eccentricities must be finite and nonnegative")
    low, high = eccentricity[eccentricity <= 1], eccentricity[eccentricity > 1]
    nlow = count // 2
    if min(len(low), len(high)) == 0:
        raise ValueError("Both e<=1 and e>1 populations are required")
    edges = np.r_[np.quantile(low, np.linspace(0, 1, nlow + 1))[:-1], 1.,
                  np.quantile(high, np.linspace(0, 1, count - nlow + 1))[1:]]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Repeated quantile boundaries: reduce the bin count")
    indices = np.clip(np.searchsorted(edges, eccentricity, side="right") - 1, 0, count - 1)
    indices[eccentricity == 1] = nlow - 1
    order = np.argsort(ids)
    return dict(particle_id=ids[order], e0=eccentricity[order],
                bin_index=indices[order], bin_edges=edges,
                bin_medians=np.array([np.median(eccentricity[indices == k]) for k in range(count)]),
                low_bin_count=np.array(nlow))


def distribution_stats(values):
    return dict(count=len(values), minimum=float(values.min()), maximum=float(values.max()),
                mean=float(values.mean()), std=float(values.std()),
                **{f"p{p}": float(np.percentile(values, p)) for p in (1, 10, 16, 50, 84, 90, 99)},
                count_e_le_1=int((values <= 1).sum()), count_e_gt_1=int((values > 1).sum()))


def prepare_initial_bins(path, counts, output):
    output.mkdir(parents=True, exist_ok=True)
    initial = get_T0_vars(path)  # Same DSB frame and point-mass mu as the reference script.
    values = initial["e_dsb"]
    result = {k: eccentricity_bins(initial["ids"], values, k) for k in counts}
    write_json(output / "statistics.json", dict(source=file_stamp(path), mu_m3_s2=MU,
               all=distribution_stats(values), e_le_1=distribution_stats(values[values <= 1]),
               e_gt_1=distribution_stats(values[values > 1])))
    fig, axes = common.plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    axes[0].hist(values, bins=np.geomspace(values.min(), values.max(), 100))
    axes[0].set(xscale="log", yscale="log", xlabel="Initial eccentricity (DSB)", ylabel="Particles",
                title="Full distribution; log axes")
    upper = np.percentile(values, 90)
    axes[1].hist(values, bins=np.linspace(0, upper, 100))
    axes[1].set(xlabel="Initial eccentricity (DSB)", ylabel="Particles", title="Central 90% range")
    for ax in axes:
        ax.axvline(1, color="crimson", ls="--", label="e = 1")
        ax.legend()
    fig.savefig(output / "eccentricity_histogram.png", dpi=180)
    common.plt.close(fig)
    for k, bins in result.items():
        np.savez_compressed(output / f"eccen_bins_{k}.npz", **bins)
        rows = [dict(bin=j, lower=bins["bin_edges"][j], upper=bins["bin_edges"][j+1],
                     **distribution_stats(bins["e0"][bins["bin_index"] == j])) for j in range(k)]
        write_csv(output / f"eccen_bins_{k}_statistics.csv", rows)
        fig, ax = common.plt.subplots(figsize=(10, 4), constrained_layout=True)
        for j in range(k):
            v = bins["e0"][bins["bin_index"] == j]
            ax.hist(v, bins=np.geomspace(max(v.min(), 1e-12), v.max(), 25),
                    label=f"{j}: {v.min():.3g} to {v.max():.3g}", alpha=.65)
        ax.set(xscale="log", yscale="log", xlabel="Initial eccentricity", ylabel="Particles")
        ax.axvline(1, color="black", ls="--")
        ax.legend(fontsize=8, ncol=2)
        fig.savefig(output / f"eccen_bins_{k}_histogram.png", dpi=180)
        common.plt.close(fig)
    return result


def tail_mean_operator(shape, sample_y, sample_x, support):
    """Sparse operator exactly reproducing bilinear resampling then the supported mean.

    Reusing it avoids allocating K full images for each size. Out-of-image samples
    and nonfinite HST samples are excluded from BOTH observed and synthetic means.
    """
    ny, nx = shape
    valid = support & (sample_y >= 0) & (sample_y <= ny-1) & (sample_x >= 0) & (sample_x <= nx-1)
    rows = np.broadcast_to(np.arange(len(sample_y))[:, None], sample_y.shape)[valid]
    y, x = sample_y[valid], sample_x[valid]
    iy, ix = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - iy, x - ix
    number = valid.sum(axis=1)
    cols, weights = [], []
    for dy, dx, weight in ((0, 0, (1-fy)*(1-fx)), (0, 1, (1-fy)*fx),
                           (1, 0, fy*(1-fx)), (1, 1, fy*fx)):
        cols.append(np.minimum(iy+dy, ny-1)*nx + np.minimum(ix+dx, nx-1))
        weights.append(weight / number[rows])
    return sparse.coo_matrix((np.concatenate(weights), (np.tile(rows, 4), np.concatenate(cols))),
                             shape=(len(sample_y), ny*nx)).tocsr()


def sparse_bin_maps(projected, bins, x_edges, y_edges):
    """Same histogram edges, ID selection and calibration as common.velocity_bin_maps."""
    index, matched = common.map_particle_bins(projected["particle_id"], bins)
    if not np.all(matched):
        raise ValueError(f"{(~matched).sum()} snapshot particle IDs absent from initial reference")
    x, y, flux = projected["x_proj_m"], projected["y_proj_m"], projected["flux"]
    xe, ye = x_edges * 1e3, y_edges * 1e3
    ix, iy = np.searchsorted(xe, x, side="right") - 1, np.searchsorted(ye, y, side="right") - 1
    ix[x == xe[-1]], iy[y == ye[-1]] = len(xe)-2, len(ye)-2
    valid = (matched & np.isfinite(flux) & (ix >= 0) & (ix < len(xe)-1)
             & (iy >= 0) & (iy < len(ye)-1))
    k = len(bins["bin_medians"])
    maps = sparse.coo_matrix((flux[valid] * CALIBRATION,
                              (iy[valid]*(len(xe)-1)+ix[valid], index[valid])),
                             shape=((len(ye)-1)*(len(xe)-1), k)).tocsc()
    return maps, np.bincount(index[matched], minlength=k)


def build_bases(runs, radii, simulation, bins_by_count, xedges, yedges, operator, output, provenance):
    """Stream each snapshot once and cache sparse maps plus reduced profiles."""
    bases = {k: [] for k in bins_by_count}
    counts = {k: [] for k in bins_by_count}
    def basis_settings(settings):
        # Solver/report-only edits do not alter cached radiometric maps. Bump the
        # version when binning, histogramming or interpolation changes.
        settings = dict(settings)
        settings["source_files"] = [s for s in settings["source_files"] if s[0] != str(Path(__file__).resolve())]
        return settings
    signature = json.dumps(basis_settings(provenance), sort_keys=True)
    stamp = hashlib.sha256(signature.encode()).hexdigest()[:16]
    cache_dir = output / "basis_cache" / stamp
    for previous in (output / "basis_cache").glob("*/provenance.json"):
        if json.dumps(basis_settings(common.read_json(previous)), sort_keys=True) == signature:
            cache_dir = previous.parent
            break
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json(cache_dir / "provenance.json", provenance)
    for j, run in enumerate(runs):
        projected = None
        for k, bins in bins_by_count.items():
            path = cache_dir / f"run_{run}_bins_{k}.npz"
            info_path = path.with_suffix(".json")
            if path.exists() and info_path.exists():
                maps = sparse.load_npz(path)
                info = common.read_json(info_path)
            else:
                if projected is None:
                    projected = common.project_snapshot(simulation / f"{run:03d}_snapshots.pkl")
                maps, population = sparse_bin_maps(projected, bins, xedges, yedges)
                info = dict(radius=projected["radius_m"], counts=population.tolist())
                sparse.save_npz(path, maps)
                write_json(info_path, info)
            if not np.isclose(info["radius"], radii[j], rtol=1e-7, atol=0):
                raise ValueError(f"Source radius mismatch at run {run}")
            bases[k].append((operator @ maps).toarray().T)
            counts[k].append(info["counts"])
        if j % 10 == 0 or j == len(runs)-1:
            print(f"{output.name}: bases {j+1}/{len(runs)}", flush=True)
    return {k: np.array(v) for k, v in bases.items()}, counts, cache_dir


def difference_matrix(size_count, bin_count):
    """Second differences in run index and eccentricity-bin index, not physical e."""
    def d2(n):
        return sparse.diags([np.ones(n-2), -2*np.ones(n-2), np.ones(n-2)], [0, 1, 2], shape=(n-2, n))
    return (sparse.kron(d2(size_count), sparse.eye(bin_count)).tocsr(),
            sparse.kron(sparse.eye(size_count), d2(bin_count)).tocsr())


def solve_nonnegative_with_baseline(a, b):
    """Eliminate the two unconstrained baseline columns by QR, then solve NNLS.

    This is algebraically the same bounded linear least-squares problem. NNLS is
    much faster on these dense regularized systems; BVLS remains a fallback for
    singular active sets or a failed first-order optimality check.
    """
    baseline = a[:, -2:]
    orthogonal, triangular = np.linalg.qr(baseline, mode="reduced")
    dust = a[:, :-2]
    projected = dust - orthogonal @ (orthogonal.T @ dust)
    target = b - orthogonal @ (orthogonal.T @ b)
    try:
        weights, _ = nnls(projected, target, maxiter=20*a.shape[1], atol=1e-10)
        offset = np.linalg.solve(triangular, orthogonal.T @ (b-dust@weights))
        solution = np.r_[weights, offset]
        residual = a@solution-b
        gradient = a.T@residual
        kkt = gradient.copy()
        kkt[:-2][weights <= 1e-10] = np.minimum(kkt[:-2][weights <= 1e-10], 0.)
        optimality = float(np.max(abs(kkt)))
        if optimality > 1e-7*(1+np.linalg.norm(b)):
            raise RuntimeError("NNLS first-order optimality check failed")
        return solution, .5*float(residual@residual), optimality, None, "nnls_projected_baseline"
    except (RuntimeError, np.linalg.LinAlgError):
        lower = np.r_[np.zeros(a.shape[1]-2), -np.inf, -np.inf]
        solved = lsq_linear(a, b, bounds=(lower, np.inf), method="bvls", tol=1e-9, max_iter=1000)
        if not solved.success:
            raise RuntimeError(f"Fit did not converge: {solved.message}")
        return solved.x, float(solved.cost), float(solved.optimality), int(solved.nit), "bvls_fallback"


def fit_profile(basis, wr, observed, errors, across, mask, mode="anchored", lambda_size=10., lambda_e=10.):
    """Solve 1/2[chi2 + lambda_size ||D_size q||^2 + lambda_e ||D_e q||^2].

    q>=0; anchored mode fixes q[:,0]=1. b0 and b1 are free. No shift, power law,
    or monotonic constraint. Fixed columns are eliminated including their penalty
    contributions. Nominal AIC/BIC are diagnostics only for this regularized fit.
    """
    ns, nk, nt = basis.shape
    if mode not in ("anchored", "free") or min(lambda_size, lambda_e) < 0:
        raise ValueError("Invalid mode or negative regularization")
    free = np.ones((ns, nk), dtype=bool)
    if mode == "anchored":
        free[:, 0] = False
    free = free.ravel()
    fixed = (~free).astype(float)
    design = (basis * wr[:, None, None]).reshape(ns*nk, nt).T
    scale = float(np.median(errors[mask]))
    xscale = max(float(np.max(abs(across[mask]))), 1.)
    baseline_design = np.column_stack((np.ones(nt), across/xscale)) * scale
    matrix = np.column_stack((design[:, free], baseline_design))
    data_matrix = matrix[mask] / errors[mask, None]
    target = (observed[mask] - design[mask] @ fixed) / errors[mask]
    rows, targets = [data_matrix], [target]
    for penalty, strength in zip(difference_matrix(ns, nk), (lambda_size, lambda_e)):
        if strength:
            penalty = penalty * np.sqrt(strength)
            rows.append(np.column_stack((penalty[:, free].toarray(), np.zeros((penalty.shape[0], 2)))))
            targets.append(-penalty @ fixed)
    a, b = np.vstack(rows), np.concatenate(targets)
    # Column scaling improves conditioning without changing the objective or bounds.
    norms = np.maximum(np.linalg.norm(a, axis=0), 1e-30)
    solution, cost, optimality, iterations, solver = solve_nonnegative_with_baseline(a/norms, b)
    parameters = solution/norms
    q = fixed.copy()
    q[free] = parameters[:-2]
    q = q.reshape(ns, nk)
    dust = np.einsum("ski,s,sk->i", basis, wr, q)
    baseline = baseline_design @ parameters[-2:]
    model = dust + baseline
    residual = (model[mask]-observed[mask])/errors[mask]
    chi2, n, p = float(residual@residual), int(mask.sum()), int(free.sum()+2)
    metrics = dict(chi2=chi2, reduced_chi2=chi2/(n-p) if n > p else None,
                   weighted_rmse=float(np.sqrt(chi2/n)), rmse=float(np.sqrt(np.mean((model[mask]-observed[mask])**2))),
                   aic=chi2+2*p, bic=chi2+np.log(n)*p, n_data=n, nominal_parameter_count=p,
                   shift_px=0., baseline_b0=float(parameters[-2]*scale),
                   baseline_b1_per_px=float(parameters[-1]*scale/xscale),
                   regularized_loss=cost, optimality=optimality,
                   active_zero_weights=int((q[free.reshape(ns, nk)] < 1e-8).sum()),
                   success=True, iterations=iterations, solver=solver)
    return dict(q=q, dust=dust, baseline=baseline, model=model, metrics=metrics)


def validation_masks(mask, folds=3, block=12, buffer=3):
    """Interleaved held-out transverse blocks with guard pixels; diagnostic, not independent data."""
    labels = (np.arange(len(mask)) // block) % folds
    for fold in range(folds):
        test = mask & (labels == fold)
        excluded = np.convolve(test.astype(int), np.ones(2*buffer+1), mode="same") > 0
        yield mask & ~excluded, test


def explore_fit(basis, wr, obs, error, across, mask, mode, lambdas, folds, block, buffer):
    trials = []
    for lam in lambdas:
        result = fit_profile(basis, wr, obs, error, across, mask, mode, lam, lam)
        scores = []
        for train, test in validation_masks(mask, folds, block, buffer):
            held = fit_profile(basis, wr, obs, error, across, train, mode, lam, lam)
            scores.append(float(np.mean(((held["model"][test]-obs[test])/error[test])**2)))
        trials.append(dict(lambda_size=lam, lambda_e=lam, validation_mse=float(np.mean(scores)),
                           validation_fold_mse=scores, training_weighted_rmse=result["metrics"]["weighted_rmse"],
                           b0=result["metrics"]["baseline_b0"], q=result["q"], result=result))
        print(f"  {mode}, K={basis.shape[1]}, lambda={lam:g}: train WRMSE={result['metrics']['weighted_rmse']:.4g}, "
              f"held-block WRMSE={np.sqrt(np.mean(scores)):.4g}", flush=True)
    best = min(trials, key=lambda t: t["validation_mse"])
    return best, trials


def save_case(folder, bins, runs, radius, wr, counts, across, observed, errors, boots, mask, best, trials, mode):
    folder.mkdir(parents=True, exist_ok=True)
    result, basis = best["result"], best["basis"]
    q, nk = result["q"], basis.shape[1]
    split = int(bins["low_bin_count"])
    components = np.einsum("ski,s,sk->ki", basis, wr, q)
    unit_components = np.einsum("ski,s->ki", basis, wr)
    unit_dust = unit_components.sum(axis=0)
    unit_model = unit_dust + result["baseline"]
    low, high = np.percentile(boots, (16, 84), axis=0)
    metrics = result["metrics"]
    metrics.update(bin_count=nk, mode=mode, lambda_size=best["lambda_size"], lambda_e=best["lambda_e"],
                   validation_weighted_rmse=float(np.sqrt(best["validation_mse"])),
                   profile_pixels_within_bootstrap_68pct=float(np.mean((result["model"][mask]>=low[mask]) & (result["model"][mask]<=high[mask]))),
                   q1_weighted_rmse=float(np.sqrt(np.mean(((unit_model[mask]-observed[mask])/errors[mask])**2))))
    write_json(folder / "fit_summary.json", dict(metrics=metrics, eccentricity_edges=bins["bin_edges"].tolist(),
               baseline_definition="b0 + b1_per_px * transverse_distance_px", q1_baseline_refitted=False,
               trials=[{k: v for k, v in t.items() if k not in ("q", "result", "basis")} for t in trials]))
    rows = [dict(run_number=int(run), radius_m=radius[s], e_bin=k, e_lower=bins["bin_edges"][k],
                 e_upper=bins["bin_edges"][k+1], e_median=bins["bin_medians"][k], source_w_r=wr[s],
                 q_r_e=q[s,k], w_r_e=wr[s]*q[s,k], initial_particle_count=int((bins["bin_index"]==k).sum()),
                 snapshot_particle_count=counts[s][k]) for s, run in enumerate(runs) for k in range(nk)]
    write_csv(folder / "w_r_e.csv", rows)
    np.savez_compressed(folder / "transverse_profiles.npz", across_px=across, observed_profile=observed,
                        profile_error=errors, fit_mask=mask, q=q, synthetic_dust_profile=result["dust"],
                        residual_baseline=result["baseline"], combined_model=result["model"],
                        q1_synthetic_dust_profile=unit_dust, q1_dust_plus_fitted_baseline=unit_model,
                        e_le_1_profile=components[:split].sum(axis=0), e_gt_1_profile=components[split:].sum(axis=0),
                        q1_e_le_1_profile=unit_components[:split].sum(axis=0), q1_e_gt_1_profile=unit_components[split:].sum(axis=0))
    template.plot_profile_comparison(folder / "transverse_profile_comparison.png", across, observed, errors,
                                    boots, result["dust"], result["baseline"], result["model"], unit_model, mask)
    fig, axes = common.plt.subplots(2, 1, figsize=(9, 6), sharex=True, constrained_layout=True)
    for ax, array, title in zip(axes, (unit_components, components), ("Before eccentricity fitting (q = 1)", "Fitted dust populations")):
        ax.plot(across, array[:split].sum(axis=0), label="e0 <= 1")
        ax.plot(across, array[split:].sum(axis=0), label="e0 > 1")
        ax.plot(across, array.sum(axis=0), "k--", label="All dust")
        ax.set(ylabel="Brightness", title=title)
        ax.legend()
    axes[-1].set_xlabel("Transverse distance [pixels]")
    fig.savefig(folder / "population_profiles.png", dpi=180)
    common.plt.close(fig)
    return metrics


def plot_weight_pair(output, radius, bins, results):
    """Use common color limits across modes; show both physical e and bin-index views."""
    from matplotlib.colors import SymLogNorm
    edges = bins["bin_edges"]
    redges = np.r_[radius[0]**2/np.sqrt(radius[0]*radius[1]), np.sqrt(radius[:-1]*radius[1:]),
                   radius[-1]**2/np.sqrt(radius[-2]*radius[-1])]
    for name in ("q", "w"):
        arrays = [r["q"] if name == "q" else r["q"]*r["wr"][:,None] for r in results.values()]
        vmax = max(a.max() for a in arrays)
        norm = SymLogNorm(linthresh=max(vmax*1e-4, 1e-30), vmin=0, vmax=max(vmax, 1e-30))
        fig, axes = common.plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
        for col, ((mode, _), values) in enumerate(zip(results.items(), arrays)):
            for row, x in enumerate((edges, np.arange(len(edges)))):
                im = axes[row,col].pcolormesh(x, redges*1e6, values, norm=norm, cmap="viridis", shading="flat")
                axes[row,col].set(yscale="log", ylabel="Particle radius [micrometers]", title=f"{mode}: {name}")
                axes[row,col].set_xlabel("Initial eccentricity" if row == 0 else "Eccentricity bin edge index")
                if row == 0:
                    axes[row,col].set_xscale("log")
                    axes[row,col].axvline(1, color="white", ls="--")
        fig.colorbar(im, ax=axes, label="q (relative weight)" if name == "q" else "w_r * q (effective weight)")
        fig.savefig(output / f"size_e_{name}_comparison.png", dpi=180)
        common.plt.close(fig)


def plot_final_image_comparison(path, observed, final, low_e, high_e, background, noise):
    """Compare full images on a shared scale with separated linear-region ticks."""
    from matplotlib.colors import AsinhNorm
    vmax = float(np.nanpercentile(observed, 99.8))
    norm = AsinhNorm(linear_width=max(noise*3, 1e-15), vmin=background-3*noise,
                     vmax=max(vmax, background+10*noise))
    fig, axes = common.plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
    for ax, data, title in zip(axes.ravel(), (observed, final, low_e, high_e),
                               ("HST", "Fitted dust + original background + noise", "Dust: e0 <= 1", "Dust: e0 > 1")):
        im = ax.imshow(data, origin="lower", norm=norm, cmap="magma")
        ax.set(title=title, xlabel="Original image x [pixel]", ylabel="Original image y [pixel]")
    colorbar = fig.colorbar(im, ax=axes, label="Brightness (shared asinh scale)", shrink=.8)
    ticks = [v for v in [-noise, 0., *[noise*10**i for i in range(6)]] if norm.vmin <= v <= norm.vmax]
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{v:.1e}" if v else "0" for v in ticks])
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=.12)
    common.plt.close(fig)


def final_images(output, runs, bins_by_count, fits, cache, wr, shape, background, noise, seed, operator, observed):
    """Restore measured scalar background and IID Gaussian noise; do not extrapolate b0+b1*y."""
    noise_image = np.random.default_rng(seed).normal(0, noise, shape)
    for k, bins in bins_by_count.items():
        images = {mode: np.zeros((2, np.prod(shape))) for mode in ("anchored", "free")}
        for s, run in enumerate(runs):
            maps = sparse.load_npz(cache / f"run_{run}_bins_{k}.npz")
            split = int(bins["low_bin_count"])
            for mode, groups in images.items():
                q = fits[k, mode]["q"][s] * wr[s]
                groups[0] += maps[:, :split] @ q[:split]
                groups[1] += maps[:, split:] @ q[split:]
        for mode, groups in images.items():
            folder = output / f"eccen_bins_{k}" / mode
            dust = groups.sum(axis=0).reshape(shape)
            reduced = operator @ dust.ravel()
            if not np.allclose(reduced, fits[k, mode]["dust"], rtol=2e-10, atol=1e-18):
                raise AssertionError("2D image reduction disagrees with fitted 1D dust profile")
            final = dust + background + noise_image
            with h5py.File(folder / "final_image.h5", "w") as handle:
                for name, array in (("intensity", final), ("dust_intensity", dust),
                                    ("e_le_1_intensity", groups[0].reshape(shape)), ("e_gt_1_intensity", groups[1].reshape(shape))):
                    handle.create_dataset(name, data=array, compression="gzip", compression_opts=4)
                handle.attrs.update(background_level=background, noise_std=noise, random_seed=seed,
                                    residual_baseline_included=False, shift_px=0., psf_enabled=False,
                                    day_code=output.name, bin_count=k, anchor_mode=mode)
            plot_final_image_comparison(folder / "final_image_comparison.png", observed, final,
                                        groups[0].reshape(shape), groups[1].reshape(shape), background, noise)
            print(f"Saved final image: {output.name}, K={k}, {mode}", flush=True)


def run_epoch(day, args, bins_by_count):
    day_code = "day_" + day
    output = args.output_dir / day_code
    output.mkdir(parents=True, exist_ok=True)
    start, end = EPOCH_RANGES[day]
    source = ROOT / "longterm_anal/old_dilate1_LinearChi2_differentSizeRange" / f"{day_code}_dilate1_LinearChi2_Lam2_Sweep/Lam2_0.0005/{day_code}_{start}-{end}_step1"
    runs, radius, wr = common.load_source_weights(source, start, end, 1)
    noise_root = ROOT / "hst_noise_analysis" / f"{day_code}_bg_noise_dilate1_tailmask_new"
    metadata_path = noise_root / "method1_tail_mask_metadata.json"
    noise_path = noise_root / "background_noise_method_comparison.csv"
    metadata = common.read_json(metadata_path)
    background, noise = common.read_background(noise_path)
    hst = ROOT / "hst_raw_JianyangLi" / common.image_fit.day_hstfile_mapping[day_code]
    observed, xe, ye, pixel_km, _ = common.image_fit.load_observation_image(str(hst), day_code, "intensity", str(output))
    along, across, sy, sx, start_fraction = common.tail_sampling_grid(metadata, None, 1., args.half_width_factor)
    rectangle = common.resample_tail(observed-background, sy, sx, np.nan)
    support = np.isfinite(rectangle)
    profile = np.nanmean(rectangle, axis=1)
    block = max(1, round(metadata["nucleus_radius_px"]))
    boots = template.block_bootstrap_profiles(rectangle, args.bootstrap_samples, block, args.seed)
    error = np.maximum(np.nanstd(boots, axis=0, ddof=1), noise/np.sqrt(np.maximum(support.sum(axis=1), 1)))
    mask = np.isfinite(profile) & np.isfinite(error) & (error > 0)
    operator = tail_mean_operator(observed.shape, sy, sx, support)
    np.savez_compressed(output / "observation_profile.npz", across_px=across, profile=profile, error=error,
                        bootstrap_profiles=boots, fit_mask=mask, support_count=support.sum(axis=1))
    simulation = ROOT / "data_high_longterm_snapshot_data" / f"{day_code}_interp"
    provenance = dict(version=1, source_files=[file_stamp(p) for p in (args.initial_snapshot, hst, metadata_path, noise_path,
                          Path(__file__), Path(common.__file__))],
                      snapshots=[file_stamp(simulation/f"{r:03d}_snapshots.pkl") for r in runs],
                      bin_edges={k: b["bin_edges"].tolist() for k,b in bins_by_count.items()},
                      half_width_factor=args.half_width_factor, psf=False, shape=list(observed.shape))
    bases, populations, cache = build_bases(runs, radius, simulation, bins_by_count, xe, ye, operator, output, provenance)
    summaries, fits = [], {}
    for k, basis in bases.items():
        case = output / f"eccen_bins_{k}"
        case.mkdir(exist_ok=True)
        np.savez_compressed(case / "transverse_basis_profiles.npz", basis_profiles=basis, runs=runs,
                            radius_m=radius, source_w_r=wr, snapshot_counts=populations[k], provenance=json.dumps(provenance))
        for mode in ("anchored", "free"):
            best, trials = explore_fit(basis, wr, profile, error, across, mask, mode, args.lambdas,
                                      args.validation_folds, args.validation_block, args.validation_buffer)
            best["basis"] = basis
            metrics = save_case(case / mode, bins_by_count[k], runs, radius, wr, populations[k], across,
                                profile, error, boots, mask, best, trials, mode)
            summaries.append(metrics)
            fits[k, mode] = {**best["result"], "wr": wr, "lambda": best["lambda_size"]}
            np.savez_compressed(case / mode / "regularization_weights.npz", lambdas=args.lambdas,
                                q=np.array([t["q"] for t in trials]))
        plot_weight_pair(case, radius, bins_by_count[k], {m: fits[k,m] for m in ("anchored", "free")})
    winner = min(summaries, key=lambda r: r["validation_weighted_rmse"])
    # Refit selected model to bootstrap profiles to expose uncertainty in the weights.
    k, mode = winner["bin_count"], winner["mode"]
    selected = fits[k,mode]
    indices = np.linspace(0, len(boots)-1, args.weight_bootstrap_samples, dtype=int)
    resampled_q, resampled_model = [], []
    for i, index in enumerate(indices):
        boot = fit_profile(bases[k], wr, boots[index], error, across, mask, mode, selected["lambda"], selected["lambda"])
        resampled_q.append(boot["q"])
        resampled_model.append(boot["model"])
        print(f"{day_code}: selected-model weight bootstrap {i+1}/{len(indices)}", flush=True)
    np.savez_compressed(output / "selected_model_bootstrap.npz", q=resampled_q, model=resampled_model, indices=indices)
    write_csv(output / "model_comparison.csv", summaries)
    write_json(output / "epoch_summary.json", dict(day_code=day_code, source_w_r=file_stamp(source/"w_r.csv"),
               run_range=[start, end], size_step=1, background_level=background, noise_std=noise,
               tail_sampling=dict(metadata=metadata, start_fraction=start_fraction, end_fraction=1.,
                                  across_count=len(across), along_count=len(along), pixel_km=pixel_km),
               bootstrap=dict(profile_samples=args.bootstrap_samples, block_px=block,
                              selected_weight_samples=args.weight_bootstrap_samples),
               validation=dict(folds=args.validation_folds, block_px=args.validation_block, buffer_px=args.validation_buffer,
                               warning="Diagnostic only: profile pixels are correlated; lambda and model selection share validation data"),
               selected_by_validation=winner, comparison=summaries, basis_cache=str(cache)))
    if not args.skip_final_images:
        final_images(output, runs, bins_by_count, fits, cache, wr, observed.shape, background, noise, args.seed,
                     operator, observed)
    return summaries


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", nargs="+", choices=EPOCH_RANGES, default=list(EPOCH_RANGES))
    parser.add_argument("--bin-counts", nargs="+", type=int, default=[5, 7, 9])
    parser.add_argument("--lambdas", nargs="+", type=float, default=[1., 10., 100.])
    parser.add_argument("--initial-snapshot", type=Path, default=ROOT / "data_high_shortterm_snapshot_data/day_0/001_snapshots.pkl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "longterm_anal/transverse_profile_eccen")
    parser.add_argument("--half-width-factor", type=float, default=10.)
    parser.add_argument("--bootstrap-samples", type=int, default=300)
    parser.add_argument("--weight-bootstrap-samples", type=int, default=20)
    parser.add_argument("--validation-folds", type=int, default=3)
    parser.add_argument("--validation-block", type=int, default=12)
    parser.add_argument("--validation-buffer", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-final-images", action="store_true")
    args = parser.parse_args()
    if args.bootstrap_samples < 2 or args.weight_bootstrap_samples < 1 or min(args.bin_counts) < 3:
        parser.error("Need >=2 profile bootstraps, >=1 weight bootstrap and >=3 bins")
    if min(args.lambdas) < 0 or args.validation_folds < 2 or args.validation_block < 1 or args.validation_buffer < 0:
        parser.error("Invalid regularization or validation configuration")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bins = prepare_initial_bins(args.initial_snapshot, args.bin_counts, args.output_dir / "initial_eccentricity")
    for day in args.days:
        run_epoch(day, args, bins)
    print(f"Completed eccentricity exploration: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
