#!/usr/bin/env python3
"""Plot the completed eccentricity experiment and assemble its PDF report.

Use the scientific Python environment with --figures-only, then an environment
with reportlab for the PDF (no scientific dependencies needed for PDF assembly).
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DAYS = ("78.65", "64.44", "83.77", "131.29")


def read(path):
    return json.loads(path.read_text())


def make_figures(root):
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib"))
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11})
    comparison = root / "comparison"
    comparison.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 2.5), constrained_layout=True)
    ax.axis("off")
    equations = [r"$e_0=\left|\frac{\mathbf{v}\times(\mathbf{r}\times\mathbf{v})}{\mu}-\frac{\mathbf{r}}{|\mathbf{r}|}\right|$",
                 r"$M_i=\sum_s\sum_k w_s q_{sk}B_{ski}+b_0+b_1x_i$",
                 r"$\mathcal{L}=\frac{1}{2}\left[\sum_i\left(\frac{M_i-H_i}{\sigma_i}\right)^2+\lambda_s\|\Delta_s^2\mathbf{q}\|_2^2+\lambda_e\|\Delta_k^2\mathbf{q}\|_2^2\right]$",
                 r"$q_{sk}\geq0;\quad q_{s0}=1\ \mathrm{(anchored)}\quad\mathrm{or}\quad q_{s0}\geq0\ \mathrm{(free)}$"]
    for position, equation in zip((.85,.60,.32,.05), equations):
        ax.text(.03,position,equation,fontsize=15,va="center")
    fig.savefig(comparison/"equations.png",dpi=200)
    plt.close(fig)
    diagnostics = {}
    all_rows = []
    for day in DAYS:
        epoch = root / f"day_{day}"
        summary = read(epoch / "epoch_summary.json")
        rows = summary["comparison"]
        all_rows.extend([dict(day_code=f"day_{day}", **row) for row in rows])
        winner = summary["selected_by_validation"]
        kbest, mbest = winner["bin_count"], winner["mode"]
        obs = np.load(epoch / "observation_profile.npz")
        x, y, error = obs["across_px"], obs["profile"], obs["error"]
        # Every main model, showing shape and standardized residuals together.
        fig, axes = plt.subplots(3, 2, figsize=(11, 10), constrained_layout=True)
        for ax, row in zip(axes.ravel(), sorted(rows, key=lambda r: (r["bin_count"], r["mode"]))):
            folder = epoch / f"eccen_bins_{row['bin_count']}" / row["mode"]
            p = np.load(folder / "transverse_profiles.npz")
            ax.fill_between(x, y-error, y+error, color="C0", alpha=.16)
            ax.plot(x, y, color="C0", lw=1, label="HST +/- profile error")
            ax.plot(x, p["combined_model"], color="C1", label="Dust + fitted baseline")
            ax.plot(x, p["synthetic_dust_profile"], "--", color="C2", lw=1, label="Synthetic dust only")
            ax.plot(x, p["q1_dust_plus_fitted_baseline"], "-.", color="C4", lw=1, label="q=1 + same baseline")
            ax.plot(x, p["residual_baseline"], ":", color=".3", lw=1, label="Residual baseline")
            ax.set(title=f"K={row['bin_count']}, {row['mode']}, lambda={row['lambda_size']:g}",
                   xlabel="Transverse distance [pixels]", ylabel="Brightness")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(0,0))
        axes[0,0].legend(fontsize=9, loc="best")
        fig.savefig(comparison / f"day_{day}_all_profiles.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
        for mode, color in (("anchored", "C0"), ("free", "C1")):
            rr = sorted([r for r in rows if r["mode"] == mode], key=lambda r:r["bin_count"])
            counts = [r["bin_count"] for r in rr]
            axes[0,0].plot(counts, [r["weighted_rmse"] for r in rr], "o-", color=color, label=mode)
            axes[0,1].plot(counts, [r["validation_weighted_rmse"] for r in rr], "o-", color=color, label=mode)
            for row in rr:
                p = np.load(epoch / f"eccen_bins_{row['bin_count']}" / mode / "transverse_profiles.npz")
                axes[1,0].plot(x, (p["combined_model"]-y)/error, lw=.8, label=f"{mode}, K={row['bin_count']}")
            axes[1,1].plot(counts, [r["profile_pixels_within_bootstrap_68pct"] for r in rr], "o-", color=color, label=mode)
        for ax, title in zip(axes.ravel(), ("Training weighted RMSE", "Held-block weighted RMSE", "Standardized residuals", "Fraction inside HST bootstrap 16-84%")):
            ax.set_title(title)
            ax.set_xlabel("Number of eccentricity bins")
            ax.grid(alpha=.2)
            ax.legend(fontsize=7)
        axes[1,0].set_xlabel("Transverse distance [pixels]")
        axes[1,0].axhline(0,color="black",lw=.7)
        fig.savefig(comparison / f"day_{day}_metrics.png", dpi=180)
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for mode in ("anchored", "free"):
            for k in (5,7,9):
                trials = read(epoch / f"eccen_bins_{k}" / mode / "fit_summary.json")["trials"]
                axes[0,0].plot([t["lambda_size"] for t in trials], [np.sqrt(t["validation_mse"]) for t in trials],
                                "o-", label=f"{mode}, K={k}")
        axes[0,0].set(xscale="log", xlabel="lambda_size = lambda_e", ylabel="Held-block weighted RMSE", title="Regularization sensitivity")
        axes[0,0].legend(fontsize=7)
        boot = np.load(epoch / "selected_model_bootstrap.npz")
        folder = epoch / f"eccen_bins_{kbest}" / mbest
        p = np.load(folder / "transverse_profiles.npz")
        q = p["q"]
        lower, upper = np.percentile(boot["model"], (16,84), axis=0)
        axes[0,1].fill_between(x, lower, upper, alpha=.3, label="Refit model bootstrap 16-84%")
        axes[0,1].plot(x, y, lw=1, color="black", label="HST")
        axes[0,1].plot(x, p["combined_model"], lw=1, label="Nominal fit")
        axes[0,1].set(title="Selected model: profile uncertainty", xlabel="Transverse distance [pixels]", ylabel="Brightness")
        axes[0,1].legend(fontsize=7)
        qlo, qhi = np.percentile(boot["q"], (16,84), axis=0)
        qmed = np.median(boot["q"],axis=0)
        width = (qhi-qlo)/(2*np.maximum(abs(q), .05))
        im = axes[1,0].imshow(width.T, origin="lower", aspect="auto", vmin=0,
                             vmax=max(float(np.percentile(width,95)),.01), cmap="magma")
        axes[1,0].set(title="Weight uncertainty / max(q, 0.05)", xlabel="Size-run index", ylabel="Eccentricity bin")
        fig.colorbar(im,ax=axes[1,0])
        sens = np.load(folder / "regularization_weights.npz")
        for lam, qs in zip(sens["lambdas"], sens["q"]):
            axes[1,1].plot(np.arange(q.shape[1]), np.mean(qs, axis=0), "o-", label=f"lambda={lam:g}")
        axes[1,1].set(title="Mean q over size runs (unweighted)", xlabel="Eccentricity bin", ylabel="Mean relative weight q")
        axes[1,1].legend(fontsize=7)
        fig.savefig(comparison / f"day_{day}_stability.png", dpi=180, bbox_inches="tight", pad_inches=.12)
        plt.close(fig)
        # Quantify low/high-e brightness contributions in central and wing windows.
        tail_width = summary["tail_sampling"]["metadata"]["tail_half_width_px"]
        pop = {}
        for prefix in ("", "q1_"):
            low, high = p[prefix+"e_le_1_profile"], p[prefix+"e_gt_1_profile"]
            for label, window in (("core", abs(x)<=tail_width), ("wings", abs(x)>tail_width)):
                total = (low+high)[window].sum()
                pop[prefix+label+"_low_e_fraction"] = float(low[window].sum()/total) if total else None
        basis = np.load(epoch/f"eccen_bins_{kbest}/transverse_basis_profiles.npz")
        binning = np.load(root/f"initial_eccentricity/eccen_bins_{kbest}.npz")
        edges = binning["bin_edges"]
        components = np.einsum("ski,s,sk->ki",basis["basis_profiles"],basis["source_w_r"],q)
        core_power = components[:, abs(x)<=tail_width].sum(axis=1)
        dominant = int(core_power.argmax())
        first_counts = basis["snapshot_counts"][0]
        split = int(binning["low_bin_count"])
        fig, axes = plt.subplots(3,1,figsize=(10,8),sharex=True,constrained_layout=True)
        for ax, prefix, title in zip(axes[:2], ("q1_", ""), ("Before eccentricity fitting (q=1)", "Selected fitted dust populations")):
            for group,label in (("e_le_1_profile","e0 <= 1"),("e_gt_1_profile","e0 > 1")):
                ax.plot(x,p[prefix+group],label=label)
            ax.set(ylabel="Brightness",title=title)
            ax.legend(fontsize=8)
        for j,component in enumerate(components):
            axes[2].plot(x,component,label=f"{edges[j]:.3g} to {edges[j+1]:.3g}")
        axes[2].set(xlabel="Transverse distance [pixels]",ylabel="Brightness",title="Fitted contributions by individual eccentricity bin")
        axes[2].legend(fontsize=8,ncol=2)
        fig.savefig(comparison/f"day_{day}_populations.png",dpi=180)
        plt.close(fig)
        diagnostics[day] = dict(selected_k=kbest, selected_mode=mbest,
                               median_relative_bootstrap_half_width=float(np.median(width)),
                               p90_relative_bootstrap_half_width=float(np.percentile(width,90)),
                               maximum_q=float(q.max()), minimum_q=float(q.min()),
                               dominant_core_bin_lower=float(edges[dominant]), dominant_core_bin_upper=float(edges[dominant+1]),
                               dominant_core_bin_fraction=float(core_power[dominant]/core_power.sum()),
                               first_size_run=int(basis["runs"][0]), first_run_low_e_survivors=int(first_counts[:split].sum()),
                               initial_low_e_count=int((binning["e0"]<=1).sum()), **pop)
    (comparison / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2)+"\n")
    with (comparison / "all_models.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)


def make_pdf(root):
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
    from reportlab.lib.pagesizes import A4
    output = root / "report"
    output.mkdir(exist_ok=True)
    destination = output / "transverse_profile_eccentricity_report.pdf"
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="CaptionSmall", fontSize=9, leading=12, spaceAfter=9, textColor=colors.HexColor("#334155")))
    styles["BodyText"].fontSize, styles["BodyText"].leading = 10, 14
    styles["BodyText"].spaceAfter = 9
    styles["Title"].textColor = colors.HexColor("#143b59")
    styles["Heading1"].textColor = colors.HexColor("#143b59")
    flow = []
    width = A4[0]-84
    def paragraph(text, style="BodyText"):
        flow.append(Paragraph(text, styles[style]))
    def heading(text):
        paragraph(text, "Heading1")
    def picture(path, height=440):
        iw, ih = ImageReader(str(path)).getSize()
        scale = min(width/iw, height/ih)
        flow.append(Image(str(path), width=iw*scale, height=ih*scale))
        flow.append(Spacer(1,8))
    def table(data, widths=None):
        tab = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
        tab.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#143b59")),
                                ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                                ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),
                                ("FONTSIZE",(0,0),(-1,-1),8.5),
                                ("TOPPADDING",(0,0),(-1,-1),6), ("BOTTOMPADDING",(0,0),(-1,-1),6),
                                ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white, colors.HexColor("#eff4f8")]),
                                ("VALIGN",(0,0),(-1,-1),"TOP")]))
        flow.extend([tab, Spacer(1,12)])
    def page():
        flow.append(PageBreak())
    summaries = {d: read(root/f"day_{d}/epoch_summary.json") for d in DAYS}
    diagnostics = read(root/"comparison/diagnostics.json")
    paragraph("Initial eccentricity and the transverse dust profile", "Title")
    paragraph("Four HST epochs | full size grids | 5, 7 and 9 eccentricity bins", "Heading2")
    paragraph("This experiment fits the measured, background-subtracted transverse brightness profile directly. "
              "It compares a fixed smallest-eccentricity weight with fully adjustable nonnegative weights, while fitting a local linear residual baseline in both cases.")
    table([["Epoch", "Size runs (step 1)", "Selected bins", "Mode", "Held-block WRMSE"]] +
          [[d, "-".join(map(str,s["run_range"])), s["selected_by_validation"]["bin_count"],
            s["selected_by_validation"]["mode"], f"{s['selected_by_validation']['validation_weighted_rmse']:.3f}"] for d,s in summaries.items()])
    paragraph("Selection is by buffered, held-out transverse blocks after a small regularization sweep. "
              "These scores are comparative diagnostics: adjacent profile samples are correlated, and the same validation splits select the regularization and model. They are not an independent test-set accuracy estimate.")
    paragraph("Compare scores within each epoch: sampling widths and uncertainty estimates differ between epochs.", "CaptionSmall")
    for day, s in summaries.items():
        winner = s["selected_by_validation"]
        a = min(r["validation_weighted_rmse"] for r in s["comparison"] if r["mode"]=="anchored")
        f = min(r["validation_weighted_rmse"] for r in s["comparison"] if r["mode"]=="free")
        paragraph(f"<b>Day {day}:</b> best anchored/free held-block WRMSE = {a:.3f}/{f:.3f}. "
                  f"Selected training WRMSE = {winner['weighted_rmse']:.3f}; q=1 with that same baseline = {winner['q1_weighted_rmse']:.3f}.")
    low_fractions = [100*diagnostics[day]["core_low_e_fraction"] for day in DAYS]
    paragraph(f"<b>Population result.</b> Across the selected fits, e0 &lt;= 1 supplies {min(low_fractions):.3g}-{max(low_fractions):.3g}% "
              "of the sampled core's dust brightness. The per-epoch population plots identify the dominant eccentricity interval. "
              "This measures the downstream region outside the nucleus mask, using the particles present in each late snapshot.")
    paragraph("All 24 main fits, all 72 regularization candidates, their validation scores, weight tables, and final images are saved alongside this report. The selected model in each epoch also has 20 block-bootstrap refits to assess weight stability.", "CaptionSmall")
    page()
    heading("Definitions and fitting method")
    picture(root/"comparison/equations.png",130)
    paragraph("<b>Initial orbital label.</b> Positions r and velocities v are already relative to the Didymos-system barycenter (DSB). "
              "With mu = G times 5.5e11 kg, h = r cross v and e-vector = (v cross h)/mu - r/|r|; e0 = |e-vector|. "
              "The first four massive bodies are excluded. This is a point-mass osculating label, not a claim that later trajectories remain Keplerian.")
    paragraph("<b>Bins and identity.</b> Bin assignments are made once from the day-0 run-001 snapshot and matched by particle ID at every size and epoch. "
              "The 5/7/9-bin models divide e0 &lt;= 1 into 2/3/4 quantile bins and e0 &gt; 1 into 3/4/5 quantile bins. "
              "The e0=1 boundary is exact; e0=1 is assigned to the lower population. Increasing K changes the population in the anchored first bin.")
    paragraph("<b>Image to profile.</b> Each epoch uses its own nucleus location and tail angle. Sampling starts one nucleus-mask radius downstream and ends at the stored tail length. "
              "The transverse half-width is ten times the stored tail half-width. Bilinear interpolation preserves one-pixel sampling; the mean is along the tail. "
              "The same finite observation support is used for every synthetic basis. Projection and Fabio radiometry are inherited from the existing scripts. No additional PSF convolution or transverse shift is applied.")
    paragraph("<b>Model.</b> D_i = sum_s sum_k w_s q_sk B_ski; M_i = D_i + b0 + b1 x_i. "
              "B_ski is the reduced brightness from one size/eccentricity population. w_s is the prior size weight. Contributions are summed, not averaged over size. "
              "The anchored model fixes q_s0=1. The free model allows every q_sk &gt;= 0. Both fit b0 and b1 without sign constraints. There is no power law or monotonic eccentricity constraint.")
    paragraph("<b>Final loss.</b> L = 0.5 [ sum_i ((M_i-H_i)/sigma_i)^2 + lambda_size sum_sk (Delta_size^2 q_sk)^2 "
              "+ lambda_e sum_sk (Delta_bin^2 q_sk)^2 ]. Second differences are on run index and bin index, not on physical eccentricity. "
              "All columns are smoothed in the free model; the anchored column has zero size curvature. Bounded linear least squares solves the complete objective.")
    paragraph("<b>Uncertainty and validation.</b> 300 contiguous along-tail block bootstraps estimate profile scatter, with a floor noise_std/sqrt(N_valid). "
              "Block length is the rounded nucleus radius. Validation holds out interleaved 12-pixel transverse blocks in three folds, excluding three guard pixels beside held-out blocks. "
              "lambda_size=lambda_e is tested at 1, 10 and 100. This linked sweep does not explore all independent pairs. The selected model is refit to 20 bootstrap profiles; those intervals are exploratory, not precise confidence limits.")
    page()
    heading("Initial eccentricity distribution")
    stats = read(root/"initial_eccentricity/statistics.json")
    allstats = stats["all"]
    paragraph(f"{allstats['count']:,} initial dust particles have finite eccentricities. "
              f"{allstats['count_e_le_1']:,} ({100*allstats['count_e_le_1']/allstats['count']:.1f}%) have e0 &lt;= 1. "
              f"The median is {allstats['p50']:.3f}, the 99th percentile is {allstats['p99']:.1f}, and the maximum is {allstats['maximum']:.3g}. "
              "The high-eccentricity tail makes equal-width bins unsuitable for resolving the central population.")
    picture(root/"initial_eccentricity/eccentricity_histogram.png",240)
    picture(root/"initial_eccentricity/eccen_bins_9_histogram.png",240)
    paragraph("Histograms retain the entire high-eccentricity range. Bin assignments and detailed statistics for 5, 7 and 9 bins are saved in initial_eccentricity. "
              "The full-range plot uses logarithmic axes; the central plot is restricted to the 90th percentile for visibility.", "CaptionSmall")
    page()
    for day, s in summaries.items():
        epoch = root/f"day_{day}"
        winner = s["selected_by_validation"]
        k, mode = winner["bin_count"], winner["mode"]
        selected = epoch/f"eccen_bins_{k}"/mode
        d = diagnostics[day]
        heading(f"Day {day}: model comparison")
        paragraph(f"Size runs {s['run_range'][0]}-{s['run_range'][1]}, step 1. Selected: {k} bins, {mode}, "
                  f"lambda_size=lambda_e={winner['lambda_size']:g}. "
                  f"There are {winner['n_data']} fitted transverse pixels and {winner['nominal_parameter_count']} nominal parameters. "
                  "Regularization couples those parameters; individual weights can be less identifiable than the fitted profile.")
        picture(root/f"comparison/day_{day}_metrics.png",350)
        table([["K", "Mode", "lambda", "Train WRMSE", "Held WRMSE", "68% coverage"]] +
              [[r["bin_count"],r["mode"],f"{r['lambda_size']:g}",f"{r['weighted_rmse']:.3f}",
                f"{r['validation_weighted_rmse']:.3f}",f"{100*r['profile_pixels_within_bootstrap_68pct']:.1f}%"] for r in s["comparison"]])
        paragraph("Coverage is the fraction of model profile pixels inside the pointwise HST bootstrap 16-84% band. "
                  "It is not the probability that a model is correct. Lower training error alone does not establish that freeing the anchor improves prediction.", "CaptionSmall")
        page()
        heading(f"Day {day}: all six profile fits")
        picture(root/f"comparison/day_{day}_all_profiles.png",580)
        paragraph("Every panel retains Synthetic dust only and the q=1 comparison. The q=1 curve uses exactly the fitted model's baseline, with no additional fit. "
                  "Different panels can have different fitted baselines and vertical scales. Negative observed wings are retained in the data.", "CaptionSmall")
        page()
        heading(f"Day {day}: narrow-tail and wing populations")
        picture(root/f"comparison/day_{day}_populations.png",390)
        paragraph(f"For the selected model, e0 &lt;= 1 supplies {100*d['core_low_e_fraction']:.3g}% of dust brightness integrated over the central window "
                  f"and {100*d['wings_low_e_fraction']:.3g}% in the wings. Before eccentricity fitting, these fractions are "
                  f"{100*d['q1_core_low_e_fraction']:.3g}% and {100*d['q1_wings_low_e_fraction']:.3g}%, respectively. "
                  "The core is |x| &lt;= the metadata tail half-width; wings are the remainder of the sampled profile. These are brightness fractions, not particle or mass fractions.")
        paragraph(f"The strongest core contribution is from e0={d['dominant_core_bin_lower']:.3g}-{d['dominant_core_bin_upper']:.3g} "
                  f"({100*d['dominant_core_bin_fraction']:.1f}% of fitted core brightness). In size run {d['first_size_run']}, "
                  f"{d['first_run_low_e_survivors']:,} of the {d['initial_low_e_count']:,} initial low-e IDs are present in the late snapshot. "
                  "Missing IDs alone do not identify their removal mechanism. The sampling also excludes the nucleus region.")
        page()
        heading(f"Day {day}: relative size-eccentricity weights")
        picture(epoch/f"eccen_bins_{k}/size_e_q_comparison.png",465)
        paragraph(f"Selected bin count K={k}; both anchor treatments are shown at their own validation-selected regularization. "
                  "The top row uses physical eccentricity and radius; the bottom row gives equal width to each eccentricity bin so the broad last bin does not hide structure. "
                  "Color limits are shared between anchor treatments. The color transform is symmetric-log with a nonnegative range.", "CaptionSmall")
        paragraph("q is relative to the pre-existing size weight. The fixed smallest-e bin is a normalization assumption on a particular population, whose extent changes with K. "
                  "Freeing that bin changes the size distribution as well as the eccentricity distribution. Correlated bases and regularization prevent interpreting every fitted q as a uniquely measured physical abundance.")
        page()
        heading(f"Day {day}: effective size-eccentricity weights")
        picture(epoch/f"eccen_bins_{k}/size_e_w_comparison.png",465)
        paragraph("Effective weight w_r_e = w_r times q_r_e. The pre-existing w_r is held fixed as a reference in both treatments. "
                  "This plot includes its size dependence, unlike the preceding relative-weight plot. Equivalent plots for all three bin counts are saved in each epoch directory.", "CaptionSmall")
        page()
        heading(f"Day {day}: stability and regularization")
        picture(root/f"comparison/day_{day}_stability.png",425)
        paragraph(f"Selected model: {k} bins, {mode}. Across its size/eccentricity cells, the median bootstrap relative half-width is "
                  f"{d['median_relative_bootstrap_half_width']:.3f}, and the 90th percentile is {d['p90_relative_bootstrap_half_width']:.3f}. "
                  "The half-width is (q84-q16)/[2 max(q_nominal,0.05)], so tiny or active-bound weights are not divided by zero. "
                  "Twenty bootstrap refits provide a coarse sensitivity diagnostic. They hold the selected model and regularization fixed and do not include model-selection uncertainty.")
        paragraph("The sensitivity sweep ties the two regularization strengths. A preferred value at 1 or 100 is at the boundary of this limited sweep, so a global optimum has not been established. "
                  "Profile stability can coexist with weight instability; the profile comparison should carry more weight than fine structure in the heatmaps.", "CaptionSmall")
        page()
        heading(f"Day {day}: final images")
        picture(selected/"final_image_comparison.png",490)
        paragraph(f"Selected model shown; all six models have saved images. Measured background = {s['background_level']:.5g}; "
                  f"Gaussian pixel noise standard deviation = {s['noise_std']:.5g}. A fixed seed (42) gives the same noise realization to models within an epoch. "
                  "HDF5 files retain dust-only, two eccentricity-population maps, and dust+background+noise. Negative noisy pixel values are retained.", "CaptionSmall")
        paragraph("The fitted one-dimensional residual baseline is not extrapolated over the 2D image. These images add the original measured scalar background only, "
                  "so their background-subtracted profile corresponds to the dust-only model plus random noise. No claim is made that IID Gaussian noise reproduces HST noise correlations.", "CaptionSmall")
        page()
    heading("Metrics, interpretation and reproducibility")
    paragraph("chi2 = sum_i [(M_i-H_i)/sigma_i]^2, excluding regularization. Weighted RMSE = sqrt(chi2/n). "
              "RMSE = sqrt(mean[(M_i-H_i)^2]) in brightness units, W m^-2 micrometer^-1 sr^-1. Nominal parameter count p is S(K-1)+2 for anchored fits or SK+2 for free fits. "
              "Reduced chi2 = chi2/(n-p) only when n&gt;p; otherwise it is saved as null. Nominal AIC = chi2+2p and BIC = chi2+p ln(n). "
              "These omit likelihood constants and use nominal rather than effective degrees of freedom; they are not used for selection here.")
    paragraph("<b>Scientific interpretation.</b> Prefer the validation ranking together with profile residuals and stability. Differences in held-block score are descriptive; "
              "this experiment does not attach formal significance to the difference between anchored and free models. The e0=1 population split is physically motivated, "
              "but orbital eccentricity alone does not specify the final projected morphology. Inspect the separated brightness contributions before drawing that conclusion.")
    training = [s["selected_by_validation"]["weighted_rmse"] for s in summaries.values()]
    paragraph(f"The selected models have training weighted RMSE {min(training):.2f}-{max(training):.2f}. "
              "Residual mismatch remains relative to the adopted profile errors, including discrepancies around the central profile. "
              "The validation selection identifies the best-scoring tested candidate; it does not establish a complete morphological match.")
    paragraph("<b>Source and implementation.</b> Primary and reference repository: ejanal. "
              "The new fit_transverse_profile_eccen.py uses fit_transverse_profile_copy.py as its template, plot_t0vars_distri.py for initial DSB eccentricity, "
              "and fit_transverse_spreading.py / hst_imageprocess/fit_image_regularize_summary.py for projection, resampling and Fabio intensity. "
              "The previous size fits are the epoch-specific Lam2_0.0005, step-1 fits under longterm_anal/old_dilate1_LinearChi2_differentSizeRange. "
              "Snapshot, metadata and source-file timestamps and sizes are recorded with each basis cache.")
    paragraph("<b>Validation.</b> Automated tests cover known orbital eccentricities, stable particle-ID mapping, the e0=1 boundary, sparse histogram equivalence, "
              "bilinear averaging equivalence, recovery of weights and a negative linear baseline, regularized objective values, and held-block guards. "
              "Each final dust image is independently reduced to a transverse profile and checked against its fitted basis sum.")
    paragraph("<b>Run again.</b> From analyze_SPH_cone: python fit_transverse_profile_eccen.py. "
              "Use --days 78.65 to run one epoch, --lambdas to change the linked regularization grid, and --skip-final-images for fitting-only experiments. "
              "Generate figures with report_transverse_profile_eccen.py --figures-only, then run the report script without that flag in an environment with reportlab.")
    paragraph("<b>Output guide.</b> initial_eccentricity contains ID assignments and statistics. Each day directory contains observation and basis profiles, "
              "model_comparison.csv, epoch_summary.json and the selected-model bootstrap. eccen_bins_K/anchored and /free contain w_r_e.csv, fit_summary.json, "
              "transverse_profiles.npz, diagnostic plots and final_image.h5. comparison contains cross-model charts and population diagnostics.")
    def footer(canvas, doc):
        canvas.setFont("Helvetica",8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(42,25,"Transverse profile | initial DSB eccentricity")
        canvas.drawRightString(A4[0]-42,25,str(doc.page))
    doc = SimpleDocTemplate(str(destination), pagesize=A4, leftMargin=42, rightMargin=42, topMargin=36, bottomMargin=42,
                            title="Transverse profile fitting with initial eccentricity", author="Eccentricity fitting analysis")
    doc.build(flow, onFirstPage=footer, onLaterPages=footer)
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"longterm_anal/transverse_profile_eccen")
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    if args.figures_only:
        make_figures(args.output_dir)
    else:
        make_pdf(args.output_dir)


if __name__ == "__main__":
    main()
