"""Scientific invariants for eccentricity binning, radiometry and constrained fits."""
import tempfile
import unittest
import pickle
from pathlib import Path

import numpy as np

import fit_transverse_profile_eccen as fit


class EccentricityProfileTests(unittest.TestCase):
    def test_reference_eccentricity_on_known_orbits(self):
        # At periapsis, v^2*r/mu = 1+e for tangential velocity.
        data = np.zeros((7, 7))
        data[1, 1] = 50
        data[4:, 0] = [21, 22, 23]
        data[4:, 1] = 100
        data[4:, 5] = np.sqrt(fit.MU / 100 * np.array([1., 1.5, 3.]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"snapshot.pkl"
            with path.open("wb") as handle:
                pickle.dump(dict(p_t=[data]), handle)
            calculated = fit.get_T0_vars(path)
        np.testing.assert_allclose(calculated["e_dsb"], [0., .5, 2.], atol=1e-14)

    def test_bins_separate_one_and_map_unsorted_ids(self):
        e = np.r_[np.linspace(.4, 1, 20), np.geomspace(1.01, 1e5, 40)]
        ids = np.arange(len(e))[::-1]
        for k in (5, 7, 9):
            bins = fit.eccentricity_bins(ids, e, k)
            indices, matched = fit.common.map_particle_bins(ids, bins)
            self.assertTrue(matched.all())
            self.assertTrue(np.all(indices[e<=1] < k//2))
            self.assertTrue(np.all(indices[e>1] >= k//2))
            self.assertEqual(indices[e==1][0], k//2-1)
            self.assertEqual(len(np.unique(indices)), k)

    def test_sparse_maps_match_reference_histogram_including_last_edge(self):
        rng = np.random.default_rng(11)
        e = np.r_[np.linspace(.4, 1, 30), np.linspace(1.1, 20, 50)]
        bins = fit.eccentricity_bins(np.arange(80), e, 5)
        projected = dict(particle_id=np.arange(80), x_proj_m=rng.uniform(-500, 3500, 80),
                         y_proj_m=rng.uniform(-500, 2500, 80), flux=rng.uniform(0, 1e-12, 80))
        projected["x_proj_m"][:3] = [0, 3000, np.nan]
        projected["y_proj_m"][:3] = [0, 2000, 1000]
        xe, ye = np.arange(4.), np.arange(3.)
        actual, counts = fit.sparse_bin_maps(projected, bins, xe, ye)
        expected, refcounts = fit.common.velocity_bin_maps(projected, bins, xe, ye)
        np.testing.assert_allclose(actual.toarray().reshape(2, 3, 5), expected, rtol=1e-14)
        np.testing.assert_array_equal(counts, refcounts)

    def test_sparse_mean_matches_bilinear_resampling_with_missing_support(self):
        rng = np.random.default_rng(2)
        image = rng.random((8, 10))
        sy, sx = rng.uniform(-1, 8, (4, 12)), rng.uniform(-1, 10, (4, 12))
        sy[0,:2], sx[0,:2] = [0, 7], [0, 9]
        rectangle = fit.common.resample_tail(image, sy, sx, np.nan)
        rectangle[1, 4] = np.nan
        op = fit.tail_mean_operator(image.shape, sy, sx, np.isfinite(rectangle))
        np.testing.assert_allclose(op@image.ravel(), np.nanmean(rectangle, axis=1), atol=1e-14)

    def test_recover_weights_and_negative_baseline_both_modes(self):
        rng = np.random.default_rng(7)
        basis, wr = rng.uniform(0, 1, (3, 5, 80)), np.array([.7, 1., .4])
        across, error = np.linspace(-30, 30, 80), np.full(80, .01)
        mask = np.ones(80, bool)
        for mode in ("anchored", "free"):
            q = rng.uniform(.1, 3, (3, 5))
            if mode == "anchored":
                q[:,0] = 1
            observed = np.einsum("ski,s,sk->i", basis, wr, q) - .2 + .003*across
            actual = fit.fit_profile(basis, wr, observed, error, across, mask, mode, 0., 0.)
            np.testing.assert_allclose(actual["q"], q, atol=1e-10)
            self.assertAlmostEqual(actual["metrics"]["baseline_b0"], -.2, places=10)
            self.assertAlmostEqual(actual["metrics"]["baseline_b1_per_px"], .003, places=10)

    def test_regularized_objective_and_constraints(self):
        rng = np.random.default_rng(8)
        basis, wr = rng.random((3, 5, 10)), np.ones(3)
        obs, err, across, mask = rng.normal(size=10), np.ones(10), np.arange(10), np.ones(10, bool)
        for mode in ("anchored", "free"):
            result = fit.fit_profile(basis, wr, obs, err, across, mask, mode, 2., 7.)
            q = result["q"]
            self.assertTrue(np.all(q >= 0))
            if mode == "anchored":
                np.testing.assert_array_equal(q[:,0], 1.)
            objective = .5*(np.sum((result["model"]-obs)**2)
                             + 2*np.sum(np.diff(q,n=2,axis=0)**2)
                             + 7*np.sum(np.diff(q,n=2,axis=1)**2))
            self.assertAlmostEqual(objective, result["metrics"]["regularized_loss"], places=8)
            self.assertIsNone(result["metrics"]["reduced_chi2"])

    def test_guarded_validation_has_no_leakage(self):
        coverage = np.zeros(120, int)
        for train, test in fit.validation_masks(np.ones(120, bool)):
            coverage += test
            self.assertFalse(np.any(train & test))
            self.assertTrue(np.all(np.abs(np.where(train)[0][:,None]-np.where(test)[0])>3))
        np.testing.assert_array_equal(coverage, 1)


if __name__ == "__main__":
    unittest.main()
