import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fit_transverse_profile as fit


class DirectProfileFitTests(unittest.TestCase):
	def test_relative_weights_are_anchored_and_monotonic(self):
		q = fit.relative_weights(np.array([[0.0, 2.0], [-2.0, 0.0]]))
		self.assertTrue(np.all(q[:, 0] == 1.0))
		self.assertTrue(np.all((q >= 0.0) & (q <= 1.0)))
		self.assertTrue(np.all(np.diff(q, axis=1) <= 0.0))

	def test_subsampled_weights_preserve_total(self):
		with tempfile.TemporaryDirectory() as temporary_dir:
			fit_dir = Path(temporary_dir) / "day_64.44_370-374_step1"
			fit_dir.mkdir()
			with (fit_dir / "w_r.csv").open("w", newline="") as handle:
				writer = csv.writer(handle)
				writer.writerow(("radius", "weights"))
				for run in range(370, 375):
					writer.writerow((run / 1e5, run - 369))
			runs, _, sampled, effective = fit.load_resampled_weights(fit_dir, 370, 374, 2)
			self.assertEqual(runs.tolist(), [370, 372, 374])
			self.assertEqual(sampled.tolist(), [1.0, 3.0, 5.0])
			self.assertTrue(np.isclose(effective.sum(), 15.0))

	def test_direct_fit_recovers_a_synthetic_profile(self):
		rng = np.random.default_rng(4)
		basis = rng.uniform(0.0, 1.0, (3, 3, 50))
		size_weights = np.array([1.0, 0.7, 0.3])
		true_q = fit.relative_weights(np.array([[0.2, -0.4], [1.0, 0.5], [-0.7, 0.8]]))
		observed = fit.common.synthesize_profile(basis, size_weights, true_q)
		across = np.linspace(-25.0, 25.0, 50)
		result = fit.fit_profile(
			basis, size_weights, observed, np.full(50, 1e-3), across,
			np.ones(50, dtype=bool), max_shift_px=0.0, lambda_size=0.0,
			lambda_velocity=0.0, baseline_order="none",
		)
		self.assertTrue(result["success"])
		self.assertTrue(np.all(np.diff(result["q"], axis=1) <= 0.0))
		self.assertTrue(np.allclose(result["profile"], observed, atol=1e-6))

	def test_joint_fit_recovers_linear_residual_baseline(self):
		rng = np.random.default_rng(8)
		basis = rng.uniform(0.0, 1.0, (2, 2, 60))
		size_weights = np.array([1.0, 0.4])
		true_q = np.array([[1.0, 1.7], [1.0, 0.6]])
		across = np.linspace(-30.0, 30.0, 60)
		b0, b1 = -7e-3, 4e-4
		synthetic = fit.common.synthesize_profile(basis, size_weights, true_q)
		observed = synthetic + b0 + b1 * across
		result = fit.fit_profile(
			basis, size_weights, observed, np.full(60, 1e-3), across,
			np.ones(60, dtype=bool), max_shift_px=0.0, lambda_size=0.0,
			lambda_velocity=0.0, baseline_order="linear",
		)
		self.assertTrue(result["success"])
		self.assertAlmostEqual(result["baseline_b0"], b0, places=7)
		self.assertAlmostEqual(result["baseline_b1_per_px"], b1, places=7)
		self.assertTrue(np.allclose(result["synthetic_profile"], synthetic, atol=1e-6))
		self.assertTrue(np.allclose(result["profile"], observed, atol=1e-6))


if __name__ == "__main__":
	unittest.main()
