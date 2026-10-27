"""Regression checks for geometric ROI particle coverage."""
import csv
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import fit_image_regularize_summary as fit


class ParticleCoverageTests(unittest.TestCase):
    def setUp(self):
        # Keep fixtures independent of the user-adjustable production cutoff.
        cutoff = mock.patch.object(fit, "MIN_FIT_PARTICLE_FRACTION", 0.001)
        cutoff.start()
        self.addCleanup(cutoff.stop)

    def test_outside_image_particles_and_empty_dataset(self):
        counts = np.array([[[10, 0], [0, 0]], [[5, 0], [0, 0]]])
        result = fit.calculate_particle_coverage(counts, [1000, 0], [True, False, False, False])
        np.testing.assert_array_equal(result['Np_roi'], [10, 0])
        self.assertEqual(result['f_j'][0], 0.01)
        self.assertTrue(np.isnan(result['f_j'][1]))

    def test_geometric_roi_independent_of_brightness_and_finite_fit_mask(self):
        counts = np.array([[[2], [3]], [[4], [1]]])
        roi = np.array([True, True, False, False])
        brightness = np.array([[[1.0], [99.0]], [[50.0], [5.0]]])
        obs = np.array([[1.0, np.nan], [1.0, 1.0]])
        X, _, filtered, _, mask = fit.prepare_linear_fit_inputs(brightness, obs, roi)
        diagnostics = fit.calculate_basis_observability(X, filtered, mask, 2.0)
        diagnostics.update(fit.calculate_particle_coverage(counts, [20], roi))
        self.assertEqual(diagnostics['Np_roi'][0], 5)
        self.assertEqual(diagnostics['f_j'][0], 0.25)
        self.assertEqual(diagnostics['a_j'][0], 0.5)
        self.assertEqual(diagnostics['s_j'][0], 1.0)

    def test_invalid_masks_and_counts_raise(self):
        with self.assertRaisesRegex(ValueError, 'ROI mask shape'):
            fit.prepare_linear_fit_inputs(np.ones((2, 2, 1)), np.ones((2, 2)), np.ones(3, dtype=bool))
        with self.assertRaisesRegex(ValueError, 'ROI mask shape'):
            fit.calculate_particle_coverage(np.zeros((2, 2, 1)), [5], [True] * 3)
        with self.assertRaisesRegex(ValueError, 'basis datasets'):
            fit.calculate_particle_coverage(np.zeros((2, 2, 1)), [5, 6], [True] * 4)
        with self.assertRaisesRegex(ValueError, 'cannot exceed'):
            fit.calculate_particle_coverage(np.ones((2, 2, 1)), [3], [True] * 4)

    def test_csv_output(self):
        diagnostics = fit.calculate_basis_observability(np.array([[2.0], [3.0]]), np.array([[2.0]]), np.array([True, False]), 1.0)
        diagnostics.update(fit.calculate_particle_coverage(np.array([[[10], [20]]]), [1000], [True, False]))
        diagnostics.update(Np_roi_fit=np.array([10]), f_j_fit=np.array([0.01]), classification=np.array(['active']))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'w_r.csv'
            fit.save_weight_table(path, [1e-6], [2.0], [0.1], [1000], diagnostics)
            with path.open() as stream:
                row = next(csv.DictReader(stream))
        for key, value in {'Np': 1000, 'Np_roi': 10, 'f_j': 0.01, 'a_j': 2, 's_j': 1, 'Np_roi_fit': 10, 'f_j_fit': 0.01}.items():
            self.assertEqual(float(row[key]), value)
        self.assertEqual(row['classification'], 'active')

    def test_projection_boundaries_and_legacy_return(self):
        # Origin: exactly on internal edges; second dust particle: outside the image.
        particles = np.zeros((6, 4))
        particles[2, 1:4] = [1e11, 0, 0]
        particles[3, 1:4] = [0, 0, 1e10]
        particles[5, 1:4] = [1e6, 1e6, 0]
        snapshot = {'p_t': [particles], 'radius_dust': 1e-6, 'Np': [2], 'day': [1.0]}
        with tempfile.TemporaryDirectory() as tmp:
            with (Path(tmp) / '001_snapshots.pkl').open('wb') as stream:
                pickle.dump(snapshot, stream)
            xedges = np.array([-1.0, 0.0, 1.0, 2.0])
            yedges = np.array([-1.0, 0.0, 1.0])
            legacy = fit.process_simu_intensity(tmp, [1], xedges, yedges)
            result = fit.process_simu_intensity(tmp, [1], xedges, yedges, return_count_maps=True)
            self.assertEqual(len(legacy), 3)
            np.testing.assert_array_equal(result[0], legacy[0])
            np.testing.assert_array_equal(result[2], [2])
            np.testing.assert_array_equal(result[3][:, :, 0], [[0, 0, 0], [0, 1, 0]])
            coverage = fit.calculate_particle_coverage(result[3], result[2], [False, False, False, False, True, False])
            self.assertEqual(coverage['f_j'][0], 0.5)
            # Final edges are inclusive, matching the brightness map.
            outer_edges = np.array([-1.0, 0.0])
            outer = fit.process_simu_intensity(tmp, [1], outer_edges, outer_edges, return_count_maps=True)
            self.assertEqual(outer[3][0, 0, 0], 1)

    def test_simple_run_writes_particle_diagnostics(self):
        brightness = np.array([[[2.0], [3.0]]])
        counts = np.array([[[10], [20]]])
        obs = (brightness[:, :, 0], np.array([0, 1, 2]), np.array([0, 1]), 1.0, {})
        diagnostics = fit.calculate_basis_observability(np.array([[2.0], [3.0]]), np.array([[2.0]]), np.array([True, False]), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            roi_file = Path(tmp) / 'roi.npy'
            bg_file = Path(tmp) / 'background.csv'
            bg_file.write_text('method,background_level,noise_std\n' + fit.BACKGROUND_METHOD + ',0,1\n')
            np.save(roi_file, [[True, False]])
            with mock.patch.object(fit, 'save_weight_table') as save:
                # Capture the table before rendering unrelated plots.
                save.side_effect = RuntimeError('table captured')
                with self.assertRaisesRegex(RuntimeError, 'table captured'):
                    fit.simple_run('test', '', '', roi_file, tmp, start=1, stop=1, bg_noise_file=bg_file,
                                   observation_data=obs, simulation_data=(brightness, np.array([1e-6]), np.array([1000]), counts))
                written = save.call_args.args[-1]
                self.assertEqual(written['Np_roi'][0], 10)
                self.assertEqual(written['f_j'][0], 0.01)


    def test_faint_basis_retained_and_unusable_bases_excluded(self):
        # Dataset 0 contributes only outside the fit, dataset 2 only on a NaN pixel.
        brightness = np.array([[[0, 0.001, 0], [0, 0.002, 0], [0, 0.003, 0], [9, 0, 8]]], dtype=float)
        counts = np.array([[[0, 1, 0], [0, 1, 0], [0, 1, 0], [1, 0, 1]]])
        roi = np.ones(4, dtype=bool)
        observation = np.array([[1., 2., 3., np.nan]])
        weights, errors, image, info, diagnostics = fit.fit_weight(
            brightness, observation, roi, [1e-6, 2e-6, 3e-6], 1., count_stack=counts, Np=[100, 1000, 100])
        np.testing.assert_allclose(weights, [0, 1000, 0], rtol=1e-5)
        self.assertTrue(np.isnan(errors[[0, 2]]).all())
        np.testing.assert_allclose(image[0, :3], [1, 2, 3], rtol=1e-5)
        np.testing.assert_array_equal(diagnostics['classification'], ['inactive', 'active', 'inactive'])
        np.testing.assert_allclose(diagnostics['f_j'], [0.01, 0.003, 0.01])
        np.testing.assert_allclose(diagnostics['f_j_fit'], [0, 0.003, 0])
        self.assertEqual(info['n_free'], 1)
        self.assertEqual(info['dof'], 2)
        self.assertEqual(info['observability_active_count'], 1)

    def test_strict_particle_fraction_cutoff(self):
        brightness = np.array([[[1., 0, 0], [0, 1., 0], [0, 0, 1.], [0, 0, 1.]]])
        counts = brightness.astype(int)
        weights, errors, _, info, diagnostics = fit.fit_weight(
            brightness, np.array([[0., 0., 2., 2.]]), np.ones(4, dtype=bool),
            [1e-6, 2e-6, 3e-6], 1., count_stack=counts, Np=[2000, 1000, 1000])
        np.testing.assert_allclose(diagnostics['f_j_fit'], [0.0005, 0.001, 0.002])
        np.testing.assert_array_equal(diagnostics['classification'], ['inactive', 'inactive', 'active'])
        np.testing.assert_allclose(weights, [0., 0., 2.], atol=1e-6)
        self.assertTrue(np.isnan(errors[:2]).all())
        self.assertEqual(info['observability_active_count'], 1)

    def test_no_particle_coverage_raises(self):
        with self.assertRaisesRegex(ValueError, 'No basis datasets satisfy'):
            fit.fit_weight(np.zeros((1, 2, 1)), np.ones((1, 2)), np.ones(2, dtype=bool),
                           [1e-6], 1., count_stack=np.zeros((1, 2, 1)), Np=[0])

    def test_regularization_uses_active_radius_grid(self):
        brightness = np.array([[[1, 0, 0], [0, 0, 1], [1, 0, 1]]], dtype=float)
        counts = brightness.astype(int)
        roi = np.ones(3, dtype=bool)
        with mock.patch.object(fit, 'REGULARIZATION_MODE', 'both'), mock.patch.object(fit, 'REG_LAMBDA_FIRST', 1.), mock.patch.object(fit, 'REG_LAMBDA_SECOND', 1.):
            weights, errors, image, info, diagnostics = fit.fit_weight(
                brightness, np.array([[2., 2., 4.]]), roi, [1e-6, 2e-6, 4e-6], 1.,
                count_stack=counts, Np=[10, 10, 10])
        np.testing.assert_allclose(weights, [2, 0, 2], atol=1e-5)
        self.assertTrue(np.isnan(errors[1]))
        self.assertEqual(info['n_regularization_residuals'], 1)


if __name__ == '__main__':
    unittest.main()
