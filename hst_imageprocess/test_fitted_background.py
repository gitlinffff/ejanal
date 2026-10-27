"""Background CSV loading and final fitted-image synthesis checks."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import h5py
import numpy as np

import fit_image_regularize_summary as fit


class FittedBackgroundTests(unittest.TestCase):
    def write_background(self, directory, level=0.1, sigma=1, method=fit.BACKGROUND_METHOD):
        path = Path(directory) / 'background.csv'
        with path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['method', 'background_level', 'noise_std'])
            writer.writerow(['other_method', 999, 999])
            writer.writerow([method, level, sigma])
        return path

    def test_load_measured_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_background(tmp, level=-0.01, sigma=0.03)
            self.assertEqual(fit.load_background_noise(path), (-0.01, 0.03))

    def test_reject_invalid_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            for level, sigma in [(float('nan'), 1), (0, 0), (0, -1), (0, float('inf'))]:
                with self.subTest(level=level, sigma=sigma):
                    with self.assertRaises(ValueError):
                        fit.load_background_noise(self.write_background(tmp, level, sigma))
            with self.assertRaisesRegex(ValueError, 'not found'):
                fit.load_background_noise(self.write_background(tmp, method='missing'))

    def test_simple_run_fits_signal_and_saves_background_and_gaussian_noise(self):
        basis = np.array([[1., 2., 3.], [0., 0., 0.]])
        observation = 2 * basis + 0.1
        original_observation = observation.copy()
        sim = basis[:, :, None]
        counts = (sim > 0).astype(int)
        obs = (observation, np.arange(4), np.arange(3), 1., {'image_file': 'unused.png'})
        with tempfile.TemporaryDirectory() as tmp:
            roi_file = Path(tmp) / 'roi.npy'
            np.save(roi_file, np.ones(basis.shape, dtype=bool))
            bg_file = self.write_background(tmp)
            # The real log renderer clips negative values in place. Simulate that
            # mutation to ensure each plot receives a copy of the final image.
            def render(image, *args):
                image[image < 0] = 0
            with mock.patch.object(fit, 'plot_fitted_image', side_effect=render), \
                 mock.patch.object(fit, 'fitting_scatterplot') as scatter, \
                 mock.patch.object(fit, 'write_fit_summary', return_value='summary.txt') as summary:
                result = fit.simple_run('test', '', '', roi_file, tmp, start=1, stop=1,
                                        bg_noise_file=bg_file, observation_data=obs,
                                        simulation_data=(sim, np.array([1e-6]), np.array([100]), counts))
                with h5py.File(Path(result['output_dir']) / 'I_fit.h5', 'r') as handle:
                    signal = handle['intensity_signal'][:]
                    final = handle['intensity'][:]
                    self.assertEqual(handle.attrs['background_level'], 0.1)
                    self.assertEqual(handle.attrs['noise_std'], 1.)
                    self.assertEqual(handle.attrs['noise_seed'], '0')
                np.testing.assert_allclose(result['weights'], [2.], atol=1e-6)
                np.testing.assert_allclose(signal, 2 * basis, atol=1e-6)
                np.testing.assert_allclose(final, signal + 0.1 + np.random.default_rng(0).normal(0, 1, basis.shape))
                self.assertLess(final[1, 1], 0)
                np.testing.assert_array_equal(scatter.call_args.args[0], final)
                np.testing.assert_array_equal(observation, original_observation)
                fit_info = summary.call_args.args[5]
                self.assertEqual(fit_info['background_level'], 0.1)
                self.assertEqual(fit_info['sigma_bg'], 1.)
                self.assertLess(fit_info['chi2_data_per_pixel'], 1e-10)
                self.assertIn('background_level', fit_info['data_residual_model'])


if __name__ == '__main__':
    unittest.main()
