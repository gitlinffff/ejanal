#!/usr/bin/env python3
"""Audit saved eccentricity-fit outputs, including reproducible Gaussian images."""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np


def verify(root, days):
    verified = []
    for day in days:
        epoch = root/f"day_{day}"
        summary = json.loads((epoch/"epoch_summary.json").read_text())
        start, end = summary["run_range"]
        reference = None
        for row in summary["comparison"]:
            count, mode = row["bin_count"], row["mode"]
            folder = epoch/f"eccen_bins_{count}"/mode
            with np.load(folder/"transverse_profiles.npz") as p:
                q = p["q"]
                assert q.shape == (end-start+1, count)
                assert np.all(np.isfinite(q)) and np.all(q >= 0)
                if mode == "anchored":
                    np.testing.assert_array_equal(q[:,0], 1)
                np.testing.assert_allclose(p["combined_model"], p["synthetic_dust_profile"]+p["residual_baseline"], rtol=1e-13)
                np.testing.assert_allclose(p["q1_dust_plus_fitted_baseline"], p["q1_synthetic_dust_profile"]+p["residual_baseline"], rtol=1e-13)
                if reference is None:
                    reference = p["q1_synthetic_dust_profile"]
                np.testing.assert_allclose(p["q1_synthetic_dust_profile"], reference, rtol=1e-12, atol=1e-20)
                mask = p["fit_mask"]
                chi2 = np.sum(((p["combined_model"][mask]-p["observed_profile"][mask])/p["profile_error"][mask])**2)
                np.testing.assert_allclose(chi2, row["chi2"], rtol=1e-12)
            with (folder/"w_r_e.csv").open() as stream:
                weights = list(csv.DictReader(stream))
            assert len(weights) == (end-start+1)*count
            assert len({(w["run_number"],w["e_bin"]) for w in weights}) == len(weights)
            for w in weights:
                np.testing.assert_allclose(float(w["w_r_e"]),float(w["source_w_r"])*float(w["q_r_e"]),rtol=1e-12)
            with h5py.File(folder/"final_image.h5") as handle:
                dust = handle["dust_intensity"][:]
                assert np.all(np.isfinite(dust)) and np.all(dust >= 0)
                np.testing.assert_allclose(dust,handle["e_le_1_intensity"][:]+handle["e_gt_1_intensity"][:],rtol=1e-13)
                assert not handle.attrs["residual_baseline_included"]
                assert handle.attrs["background_level"] == summary["background_level"]
                assert handle.attrs["noise_std"] == summary["noise_std"]
                noise = np.random.default_rng(handle.attrs["random_seed"]).normal(0,handle.attrs["noise_std"],dust.shape)
                np.testing.assert_array_equal(handle["intensity"][:],dust+handle.attrs["background_level"]+noise)
                assert abs(noise.mean()) < 5*handle.attrs["noise_std"]/np.sqrt(noise.size)
                np.testing.assert_allclose(noise.std(),handle.attrs["noise_std"],rtol=.005)
            assert row["success"]
            if row["n_data"] <= row["nominal_parameter_count"]:
                assert row["reduced_chi2"] is None
            verified.append(dict(day=day,bins=count,mode=mode,checks="passed"))
            print(f"Verified {day}: {count} bins, {mode}",flush=True)
        with np.load(epoch/"selected_model_bootstrap.npz") as boot:
            assert len(boot["q"]) == summary["bootstrap"]["selected_weight_samples"]
            assert np.isfinite(boot["q"]).all() and np.isfinite(boot["model"]).all()
    (root/"verification_summary.json").write_text(json.dumps(dict(cases=verified,case_count=len(verified)),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=Path(__file__).resolve().parents[4]/"longterm_anal/transverse_profile_eccen")
    parser.add_argument("--days",nargs="+",default=["64.44","78.65","83.77","131.29"])
    args = parser.parse_args()
    verify(args.output_dir,args.days)
