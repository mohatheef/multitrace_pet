"""Unit tests for ResidualFDGExplorer.physics."""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

# Allow running directly with PythonSlicer from any working directory.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import physics  # noqa: E402


class TestPhysics(unittest.TestCase):
    def test_residual_fraction_at_4_2h_and_2_0h(self) -> None:
        self.assertAlmostEqual(physics.scan_start_delta_min(4.2), 352.0, places=6)
        self.assertAlmostEqual(physics.scan_start_delta_min(2.0), 220.0, places=6)

        r_4_2 = physics.residual_fraction(4.2)
        r_2_0 = physics.residual_fraction(2.0)
        self.assertAlmostEqual(r_4_2, 0.108, delta=0.001)
        self.assertAlmostEqual(r_2_0, 0.249, delta=0.001)

    def test_suv_contamination_matches_analytical_formula(self) -> None:
        suv_f = 8.5
        suv_t = 4.2
        dose_f = 0.5
        delay_h = 1.5
        g = 1.2

        fdg_bq = np.array([physics.fdg_suv_to_bq_per_ml(suv_f, dose_f)], dtype=np.float64)
        tate_bq = np.array([physics.tate_suv_to_bq_per_ml(suv_t)], dtype=np.float64)

        mixed_bq = physics.mix_images(tate_bq, fdg_bq, delay_h=delay_h, g=g)
        mixed_suv = physics.bq_per_ml_to_tate_suv(mixed_bq)[0]
        actual_contam = mixed_suv - suv_t

        r = physics.residual_fraction(delay_h)
        expected_contam = r * g * suv_f * (dose_f / 3.0) * (2.0 ** (30.0 / physics.HALF_LIFE_MIN))
        self.assertAlmostEqual(actual_contam, expected_contam, places=10)
        self.assertAlmostEqual(
            actual_contam,
            physics.theoretical_suv_contamination(suv_f, dose_f, delay_h, g=g),
            places=10,
        )

    def test_perfect_correction_when_g1_shift0_no_noise(self) -> None:
        rng = np.random.default_rng(42)
        tate_suv = rng.uniform(0.0, 20.0, size=(16, 16, 16))
        fdg_suv = rng.uniform(0.0, 25.0, size=(16, 16, 16))

        tate_bq = physics.tate_suv_to_bq_per_ml(tate_suv)
        fdg_bq = physics.fdg_suv_to_bq_per_ml(fdg_suv, dose_f_mbq_per_kg=0.5)

        for delay_h in (1.0, 2.0, 4.2):
            mixed_bq = physics.mix_images(tate_bq, fdg_bq, delay_h=delay_h, g=1.0)
            corrected_bq = physics.correct_image(mixed_bq, fdg_bq, delay_h=delay_h, shift_mm=0.0)
            corrected_suv = physics.bq_per_ml_to_tate_suv(corrected_bq)
            max_err = np.max(np.abs(corrected_suv - tate_suv))
            self.assertLess(max_err, 1e-3)

    def test_halving_fdg_dose_halves_noise_free_contamination(self) -> None:
        suv_f = 20.0
        suv_t = 5.4
        delay_h = 1.0
        g = 1.15

        tate_bq = np.array([physics.tate_suv_to_bq_per_ml(suv_t)])
        fdg_full = np.array([physics.fdg_suv_to_bq_per_ml(suv_f, dose_f_mbq_per_kg=0.5)])
        fdg_half = np.array([physics.fdg_suv_to_bq_per_ml(suv_f, dose_f_mbq_per_kg=0.25)])

        mixed_full_suv = physics.bq_per_ml_to_tate_suv(physics.mix_images(tate_bq, fdg_full, delay_h, g=g))[0]
        mixed_half_suv = physics.bq_per_ml_to_tate_suv(physics.mix_images(tate_bq, fdg_half, delay_h, g=g))[0]

        contam_full = mixed_full_suv - suv_t
        contam_half = mixed_half_suv - suv_t
        self.assertAlmostEqual(contam_half, 0.5 * contam_full, places=10)

    def test_correction_retains_negatives_and_subvoxel_shift(self) -> None:
        # When g < 1 (or misaligned), subtraction can produce negative values; they must be kept.
        tate_bq = np.zeros((1, 1, 5), dtype=np.float64)
        fdg_bq = np.array([[[0.0, 100.0, 200.0, 100.0, 0.0]]], dtype=np.float64)

        mixed_bq = physics.mix_images(tate_bq, fdg_bq, delay_h=1.0, g=0.7)
        corrected_bq = physics.correct_image(mixed_bq, fdg_bq, delay_h=1.0, shift_mm=0.0)
        self.assertTrue(np.any(corrected_bq < 0.0))

        # 1 mm shift with 2 mm voxels = 0.5 voxel shift: midpoint between 0 and 100 is 50.
        shifted = physics.shift_array_1d(fdg_bq, shift_voxels=0.5, axis=2)
        np.testing.assert_allclose(shifted[0, 0], [0.0, 50.0, 150.0, 150.0, 50.0], atol=1e-10)

    def test_phantom_masks_disjoint_and_inside_liver(self) -> None:
        masks = physics.build_phantom_masks()
        liver = masks["liver"]
        regions = ["liver_ref", "A", "B", "C", "D"]
        for name in regions:
            self.assertGreater(int(np.sum(masks[name])), 0)
            self.assertTrue(np.all(liver[masks[name]]), f"{name} extends outside liver")

        for i, r1 in enumerate(regions):
            for r2 in regions[i + 1 :]:
                self.assertFalse(np.any(masks[r1] & masks[r2]), f"{r1} overlaps {r2}")

    def test_phantom_noise_free_and_liver_cov(self) -> None:
        fdg_true, tate_true, masks = physics.build_true_suv_volumes()

        # Noise off, g=1, shift=0 => corrected equals truth within 1e-3
        res_clean = physics.simulate_volumes(
            fdg_true, tate_true, masks, delay_h=2.0, dose_f_mbq_per_kg=0.5, g=1.0, shift_mm=0.0, noise_enabled=False
        )
        self.assertLess(np.max(np.abs(res_clean["error_suv"])), 1e-3)

        # Noise on at 0.5 MBq/kg: liver CoV ~ 0.13 on FDG, ~ 0.10 on mixed
        res_05 = physics.simulate_volumes(
            fdg_true, tate_true, masks, delay_h=2.0, dose_f_mbq_per_kg=0.5, g=1.0, shift_mm=0.0, noise_enabled=True
        )
        ref = masks["liver_ref"]
        fdg_cov_05 = np.std(res_05["fdg_suv"][ref]) / np.mean(res_05["fdg_suv"][ref])
        mixed_cov_05 = np.std(res_05["mixed_suv"][ref]) / np.mean(res_05["mixed_suv"][ref])
        self.assertAlmostEqual(fdg_cov_05, 0.13, delta=0.015)
        self.assertAlmostEqual(mixed_cov_05, 0.10, delta=0.015)

        # Noise on at 0.25 MBq/kg: FDG CoV ~ 0.13 * sqrt(2)
        res_025 = physics.simulate_volumes(
            fdg_true, tate_true, masks, delay_h=2.0, dose_f_mbq_per_kg=0.25, g=1.0, shift_mm=0.0, noise_enabled=True
        )
        fdg_cov_025 = np.std(res_025["fdg_suv"][ref]) / np.mean(res_025["fdg_suv"][ref])
        self.assertAlmostEqual(fdg_cov_025, 0.13 * np.sqrt(2.0), delta=0.02)

    def test_lesion_metrics_borderline_d_flips_at_short_delay(self) -> None:
        fdg_true, tate_true, masks = physics.build_true_suv_volumes()
        sim = physics.simulate_volumes(
            fdg_true, tate_true, masks, delay_h=1.0, dose_f_mbq_per_kg=0.5, g=1.0, shift_mm=0.0, noise_enabled=False
        )
        rows = {r["lesion"]: r for r in physics.compute_lesion_metrics(sim, masks)}
        d = rows["D"]
        self.assertEqual(d["true_call"], "Negative")
        self.assertEqual(d["mixed_call"], "Positive")
        self.assertTrue(d["mixed_mismatch"])
        self.assertEqual(d["corrected_call"], "Negative")
        self.assertFalse(d["corrected_mismatch"])

    def test_delay_sweep_errors(self) -> None:
        fdg_true, tate_true, masks = physics.build_true_suv_volumes()
        sweep = physics.compute_delay_sweep_errors(
            fdg_true, tate_true, masks, dose_f_mbq_per_kg=0.5, g=1.0, shift_mm=0.0
        )
        self.assertEqual(len(sweep["delays_h"]), 17)
        # At g=1, shift=0, corrected error is identically 0 across all delays.
        for name in ("A", "B", "C", "D"):
            self.assertTrue(np.allclose(sweep["corrected"][name], 0.0, atol=1e-10))
            # Uncorrected error decreases monotonically as delay increases.
            self.assertGreater(sweep["uncorrected"][name][0], sweep["uncorrected"][name][-1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
