import glob
import os
import re
from dataclasses import dataclass
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# -----------------------------
# User-adjustable fit settings
# -----------------------------
MIN_POINTS_PER_SEGMENT = 4
MIN_TOTAL_FIT_POINTS = 8
MAX_LOG_WEIGHT_ERROR = 0.5       # dex; 0.5 dex means uncertainty is about a factor of 3
END_TRIM_FRACTION = 0.00
END_TRIM_PENALTY = 0.02          # BIC-like penalty per trimmed endpoint
OUTLIER_Z_THRESHOLD = 5.0        # reject isolated interior points only if error-normalized deviation is large
DELTA_BIC_THRESHOLD = 4.0        # require this BIC improvement before accepting a two-piece fit
SUMMARY_FILENAME = "w_r_fit_summary.csv"
PLOT_FILENAME = "w_r.png"
PLOT_FIX_YLIM = (1e-2, 1e3)      # fixed y limits. Set to 'None' if using automatic y limits
#TRUE_REFERENCE = "/Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed/day_64.44_370-500_step1/w_r.csv"
TRUE_REFERENCE = None # set None to skip plotting the reference line.

@dataclass
class LineFit:
    slope: float
    intercept: float
    slope_err: float
    chi2: float
    reduced_chi2: float
    bic: float
    n_points: int
    dof: int


@dataclass
class FitChoice:
    segments: list
    transition_idx: Optional[int]
    chi2: float
    bic: float
    model: str


def log_weight_error(weights, errors):
    """Propagate weight uncertainty into log10(weight) uncertainty."""
    return errors / (weights * np.log(10.0))


def finite_positive_mask(radius, weights, errors):
    """Keep only mathematically valid points for log-log fitting."""
    return (
        np.isfinite(radius)
        & np.isfinite(weights)
        & np.isfinite(errors)
        & (radius > 0.0)
        & (weights > 0.0)
        & (errors > 0.0)
    )


def confidence_mask(radius, weights, errors, max_log_w_err=MAX_LOG_WEIGHT_ERROR):
    """Keep points whose formal log-weight uncertainty is not too large."""
    valid = finite_positive_mask(radius, weights, errors)
    mask = np.zeros_like(valid, dtype=bool)
    if np.any(valid):
        lwe = log_weight_error(weights[valid], errors[valid])
        mask[valid] = np.isfinite(lwe) & (lwe > 0.0) & (lwe <= max_log_w_err)
    return mask


def weighted_log_line_fit(radius, weights, errors, n_model_params=2):
    """Weighted fit: log10(weights) = slope * log10(radius) + intercept."""
    log_r = np.log10(radius)
    log_w = np.log10(weights)
    log_w_err = log_weight_error(weights, errors)

    valid = np.isfinite(log_r) & np.isfinite(log_w) & np.isfinite(log_w_err) & (log_w_err > 0.0)
    log_r = log_r[valid]
    log_w = log_w[valid]
    log_w_err = log_w_err[valid]

    n = len(log_r)
    if n < 2:
        return LineFit(np.nan, np.nan, np.nan, np.inf, np.inf, np.inf, n, 0)

    A = np.column_stack([log_r, np.ones(n)])
    inv_var = 1.0 / log_w_err**2
    ata = A.T @ (inv_var[:, None] * A)
    aty = A.T @ (inv_var * log_w)

    cov = np.linalg.pinv(ata)
    slope, intercept = cov @ aty

    residual = log_w - (slope * log_r + intercept)
    weighted_residual = residual / log_w_err
    chi2 = float(np.sum(weighted_residual**2))
    dof = max(n - 2, 0)
    reduced_chi2 = chi2 / dof if dof > 0 else np.inf

    # The errors are formal. Scaling by reduced_chi2 makes the slope error more conservative
    # when the scatter is larger than the supplied error bars imply.
    scale = reduced_chi2 if np.isfinite(reduced_chi2) and reduced_chi2 > 1.0 else 1.0
    slope_err = float(np.sqrt(max(cov[0, 0] * scale, 0.0)))
    bic = float(chi2 + n_model_params * np.log(max(n, 1)))

    return LineFit(float(slope), float(intercept), slope_err, chi2, reduced_chi2, bic, n, dof)


def evaluate_piecewise_fit(radius, weights, errors, min_points=MIN_POINTS_PER_SEGMENT):
    """
    Choose between one-line and two-line weighted log-log fits.

    transition_idx is the last point in the left segment.
    A two-piece model is accepted only if it improves BIC by DELTA_BIC_THRESHOLD.
    """
    one = weighted_log_line_fit(radius, weights, errors, n_model_params=2)
    best = FitChoice(
        segments=[(slice(None), one)],
        transition_idx=None,
        chi2=one.chi2,
        bic=one.bic,
        model="single",
    )

    n = len(radius)
    if n < 2 * min_points:
        return best

    best_two = None
    for split_idx in range(min_points - 1, n - min_points):
        left = weighted_log_line_fit(radius[: split_idx + 1], weights[: split_idx + 1], errors[: split_idx + 1], n_model_params=2)
        right = weighted_log_line_fit(radius[split_idx + 1 :], weights[split_idx + 1 :], errors[split_idx + 1 :], n_model_params=2)
        if not np.isfinite(left.chi2 + right.chi2):
            continue

        chi2_two = left.chi2 + right.chi2
        # Four line parameters plus one searched transition location.
        bic_two = chi2_two + 5 * np.log(n)
        candidate = FitChoice(
            segments=[(slice(0, split_idx + 1), left), (slice(split_idx + 1, None), right)],
            transition_idx=split_idx,
            chi2=chi2_two,
            bic=float(bic_two),
            model="piecewise",
        )
        if best_two is None or candidate.bic < best_two.bic:
            best_two = candidate

    print(one.bic - best_two.bic)
    if best_two is not None and (one.bic - best_two.bic) > DELTA_BIC_THRESHOLD:
        return best_two
    return best


def select_fit_core(radius, weights, errors, min_points=MIN_TOTAL_FIT_POINTS):
    """
    Trim deviant endpoint hooks while keeping one contiguous fitting core.

    For speed, endpoint trimming is scored with a single weighted line. The final
    one-line vs two-line decision is made after trimming with BIC.
    """
    n = len(radius)
    if n <= min_points:
        return slice(None)

    max_trim = min(max(3, int(np.ceil(n * END_TRIM_FRACTION))), n - min_points)
    best_slice = slice(None)
    best_score = weighted_log_line_fit(radius, weights, errors).bic

    for left_trim in range(max_trim + 1):
        for right_trim in range(max_trim + 1):
            start = left_trim
            stop = n - right_trim
            if stop - start < min_points:
                continue
            fit = weighted_log_line_fit(radius[start:stop], weights[start:stop], errors[start:stop])
            score = fit.bic + END_TRIM_PENALTY * (left_trim + right_trim)
            if score < best_score:
                best_score = score
                best_slice = slice(start, stop)

    return best_slice


def reject_internal_outliers(radius, weights, errors, min_points=MIN_TOTAL_FIT_POINTS):
    """Reject isolated interior points using error-normalized local interpolation residuals."""
    keep = np.ones(len(radius), dtype=bool)
    if len(radius) < min_points + 2:
        return keep

    while keep.sum() >= min_points + 1:
        idx_all = np.flatnonzero(keep)
        log_r = np.log10(radius[idx_all])
        log_w = np.log10(weights[idx_all])
        log_w_err = log_weight_error(weights[idx_all], errors[idx_all])
        z = np.full(len(idx_all), np.nan)

        for j in range(1, len(idx_all) - 1):
            denom = log_r[j + 1] - log_r[j - 1]
            if denom == 0.0:
                local_ref = 0.5 * (log_w[j - 1] + log_w[j + 1])
            else:
                frac = (log_r[j] - log_r[j - 1]) / denom
                local_ref = log_w[j - 1] + frac * (log_w[j + 1] - log_w[j - 1])
            z[j] = abs(log_w[j] - local_ref) / log_w_err[j]

        bad = np.flatnonzero(z > OUTLIER_Z_THRESHOLD)
        if len(bad) == 0:
            break

        worst_local = bad[np.nanargmax(z[bad])]
        keep[idx_all[worst_local]] = False

    if keep.sum() < min_points:
        return np.ones(len(radius), dtype=bool)
    return keep


def add_radius_note(begin_radius, transition_text, end_radius):
    """Print beginning, transition, and end radius on the plot in the requested order."""
    lines = [
        f"begin = {begin_radius:.3e} m",
        f"transition = {transition_text}",
        f"end = {end_radius:.3e} m",
    ]
    plt.gca().text(
        0.03,
        0.03,
        "\n".join(lines),
        transform=plt.gca().transAxes,
        fontsize=10,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )


def load_true_reference(path):
    """Load reference radius/weight data for plotting, or return None when disabled."""
    if path is None:
        return None

    if not os.path.exists(path):
        print(f"Warning: TRUE_REFERENCE not found: {path}")
        return None

    df = pd.read_csv(path)
    required = {"radius", "weights"}
    missing = required - set(df.columns)
    if missing:
        print(f"Warning: TRUE_REFERENCE is missing columns: {sorted(missing)}")
        return None

    radius = df["radius"].to_numpy(dtype=float)
    weights = df["weights"].to_numpy(dtype=float)
    valid = np.isfinite(radius) & np.isfinite(weights) & (radius > 0.0) & (weights > 0.0)
    if not np.any(valid):
        print(f"Warning: TRUE_REFERENCE has no positive finite radius/weights: {path}")
        return None

    radius = radius[valid]
    weights = weights[valid]
    order = np.argsort(radius)
    return radius[order], weights[order]


def parse_subdir_metadata(wdir):
    sub_dir = os.path.basename(wdir)
    match = re.match(r"^day_(?P<day_number>\d+(?:\.\d+)?)_.+_step(?P<step_number>\d+)$", sub_dir)
    return {
        "sub_dir": sub_dir,
        "day_number": float(match.group("day_number")) if match else np.nan,
        "step_number": int(match.group("step_number")) if match else np.nan,
    }


def build_summary_row(wdir, fit_radius, fit_choice, counts):
    row = parse_subdir_metadata(wdir)
    first_segment = fit_choice.segments[0][1]
    row.update(
        {
            "model": fit_choice.model,
            "n_total": counts["n_total"],
            "n_valid": counts["n_valid"],
            "n_low_confidence": counts["n_low_confidence"],
            "n_trimmed_or_outlier": counts["n_trimmed_or_outlier"],
            "n_fit": len(fit_radius),
            "bic": fit_choice.bic,
            "chi2": fit_choice.chi2,
            "transition_radius": np.nan,
            "fit1_start_radius": fit_radius[0],
            "fit1_end_radius": fit_radius[-1],
            "fit1_slope": first_segment.slope,
            "fit1_slope_error": first_segment.slope_err,
            "fit1_reduced_chi2": first_segment.reduced_chi2,
            "fit2_start_radius": np.nan,
            "fit2_end_radius": np.nan,
            "fit2_slope": np.nan,
            "fit2_slope_error": np.nan,
            "fit2_reduced_chi2": np.nan,
        }
    )

    if fit_choice.transition_idx is not None:
        left_slice, left_fit = fit_choice.segments[0]
        right_slice, right_fit = fit_choice.segments[1]
        transition_radius = fit_radius[fit_choice.transition_idx]
        row.update(
            {
                "transition_radius": transition_radius,
                "fit1_start_radius": fit_radius[left_slice][0],
                "fit1_end_radius": fit_radius[left_slice][-1],
                "fit1_slope": left_fit.slope,
                "fit1_slope_error": left_fit.slope_err,
                "fit1_reduced_chi2": left_fit.reduced_chi2,
                "fit2_start_radius": fit_radius[right_slice][0],
                "fit2_end_radius": fit_radius[right_slice][-1],
                "fit2_slope": right_fit.slope,
                "fit2_slope_error": right_fit.slope_err,
                "fit2_reduced_chi2": right_fit.reduced_chi2,
            }
        )
    return row


def plot_w_r_auto(radius, weights, errors, wdir):
	"""Plot weights vs radius and weighted one-break piecewise power-law fit."""
	order = np.argsort(radius)
	radius = radius[order]
	weights = weights[order]
	errors = errors[order]

	valid = finite_positive_mask(radius, weights, errors)
	confident = confidence_mask(radius, weights, errors)
	fit_candidate = confident.copy()

	if fit_candidate.sum() < MIN_TOTAL_FIT_POINTS:
		print(f"Warning: only {fit_candidate.sum()} high-confidence points in {wdir}; falling back to all valid points.")
		fit_candidate = valid.copy()

	candidate_idx = np.flatnonzero(fit_candidate)
	cand_radius = radius[candidate_idx]
	cand_weights = weights[candidate_idx]
	cand_errors = errors[candidate_idx]

	core_slice = select_fit_core(cand_radius, cand_weights, cand_errors)
	core_idx = candidate_idx[core_slice]
	core_radius = radius[core_idx]
	core_weights = weights[core_idx]
	core_errors = errors[core_idx]

	core_keep = reject_internal_outliers(core_radius, core_weights, core_errors)
	fit_idx = core_idx[core_keep]

	fit_mask = np.zeros(len(radius), dtype=bool)
	fit_mask[fit_idx] = True
	fit_radius = radius[fit_mask]
	fit_weights = weights[fit_mask]
	fit_errors = errors[fit_mask]

	if len(fit_radius) < MIN_TOTAL_FIT_POINTS:
		print(f"Warning: too few final fit points in {wdir}; using candidate points instead.")
		fit_mask = fit_candidate
		fit_radius = radius[fit_mask]
		fit_weights = weights[fit_mask]
		fit_errors = errors[fit_mask]

	fit_choice = evaluate_piecewise_fit(fit_radius, fit_weights, fit_errors)

	counts = {
		"n_total": len(radius),
		"n_valid": int(valid.sum()),
		"n_low_confidence": int((valid & ~confident).sum()),
		"n_trimmed_or_outlier": int((fit_candidate & ~fit_mask).sum()),
	}

	plt.figure(figsize=(8, 6))
	true_reference = load_true_reference(TRUE_REFERENCE)
	if true_reference is not None:
		ref_radius, ref_weights = true_reference
		plt.loglog(ref_radius, ref_weights, "b--", linewidth=1.5, alpha=0.65, zorder=9, label="True reference")

	# Plot all valid data with error bars; invalid data are ignored because log axes cannot show them.
	if np.any(valid):
		plt.errorbar(
			radius[valid],
			weights[valid],
			yerr=errors[valid],
			fmt="o",
			ms=4,
			capsize=3,
			alpha=0.28,
			label="All valid weights",
		)

	low_conf = valid & ~confident
	if np.any(low_conf):
		plt.loglog(radius[low_conf], weights[low_conf], "x", ms=6, mew=1.2, label="Low-confidence")

	rejected = fit_candidate & ~fit_mask
	if np.any(rejected):
		plt.loglog(radius[rejected], weights[rejected], "rx", ms=6, mew=1.5, label="Trimmed / outlier")

	plt.loglog(radius[fit_mask], weights[fit_mask], "o", ms=4, color="#289451", alpha=0.75, label="Used in fit")

	colors = ["#8c564b", "#ff7f0e"]
	for i, (ss, fit) in enumerate(fit_choice.segments):
		xp = fit_radius[ss]
		fit_line = 10.0**fit.intercept * xp**fit.slope
		label = f"Fit {i + 1}: slope={fit.slope:.2f}±{fit.slope_err:.2f}"
		plt.loglog(xp, fit_line, "--", color=colors[i % len(colors)], linewidth=1.5, zorder=10, label=label)

	if fit_choice.transition_idx is not None:
		transition_radius = fit_radius[fit_choice.transition_idx]
		plt.axvline(transition_radius, color="0.4", linestyle=":", linewidth=1)
		transition_text = f"{transition_radius:.3e} m"
	else:
		transition_text = "N/A (single fit)"

	add_radius_note(fit_radius[0], transition_text, fit_radius[-1])

	if PLOT_FIX_YLIM is not None:
		plt.ylim(*PLOT_FIX_YLIM)
	else:
		positive_weights = weights[valid]
		if len(positive_weights) > 0:
			plt.ylim(positive_weights.min() * 0.1, positive_weights.max() * 10.0)

	plt.xlabel("Particle Radius (m)")
	plt.ylabel("Fitted Weights")
	plt.title("Weights vs. Radius")
	plt.legend(fontsize=9)
	plt.grid(True, which="both", ls="--", linewidth=0.5)
	plt.savefig(os.path.join(wdir, PLOT_FILENAME), dpi=150, bbox_inches="tight", pad_inches=0.1)
	plt.close()

	return build_summary_row(wdir, fit_radius, fit_choice, counts)


def plot_w(wdir):
    """Read w_r.csv from one subdirectory, create plot, and return one summary row."""
    filepath = os.path.join(wdir, "w_r.csv")
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        return None

    df = pd.read_csv(filepath)
    required = {"radius", "weights", "errors"}
    missing = required - set(df.columns)
    if missing:
        print(f"Error: {filepath} is missing columns: {sorted(missing)}")
        return None

    row = plot_w_r_auto(
        df["radius"].to_numpy(dtype=float),
        df["weights"].to_numpy(dtype=float),
        df["errors"].to_numpy(dtype=float),
        wdir,
    )
    print(f"Plot saved as {os.path.join(wdir, PLOT_FILENAME)}")
    return row


def process_base_dir(base_dir):
    """Process all immediate subdirectories containing w_r.csv."""
    sub_dirs = sorted(path for path in glob.glob(os.path.join(base_dir, "*")) if os.path.isdir(path))
    rows = []
    for wdir in sub_dirs:
        row = plot_w(wdir)
        if row is not None:
            rows.append(row)

    if not rows:
        print("No valid w_r.csv files were processed.")
        return None

    summary_path = os.path.join(base_dir, SUMMARY_FILENAME)
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"Summary saved as {summary_path}")
    return summary_path


if __name__ == "__main__":
	BASE_DIR=f"/Users/linfel/didymos/longterm_anal/day_64.44_AutoMask_NuclRm_LogFit_Reg_Lam1_2.0"
	process_base_dir(BASE_DIR)
#	for i in range(6):
#		BASE_DIR=f"/Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed/fits_regularized_lam1_2.0/auto_mask/artif_scale{i}"
#		process_base_dir(BASE_DIR)
#		BASE_DIR=f"/Users/linfel/didymos/test_tail_extraction/day_64.44_artif_Noise_BGfixed/fits_regularized_lam1_2.0/polygon_mask/artif_scale{i}"
#		process_base_dir(BASE_DIR)
