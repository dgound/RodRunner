"""Regression tests for the per-Location Z model, in detector planes."""
import json
import unittest

import numpy as np

from pipeline import drift_correct as dc


class AdaptiveZDriftTest(unittest.TestCase):
    def setUp(self):
        self.tps = [f'TP{i:03d}' for i in range(7)]
        self.ref = self.tps[0]
        self.low = {tp: (False, False, False) for tp in self.tps}
        self.spread = {tp: (1., 0., 0.) for tp in self.tps}
        self.spread[self.ref] = (0., 0., 0.)

    def fit(self, medians, weighted=None):
        if weighted is None:
            weighted = medians
        self.raw = {tp: (v, 0., 0.) for tp, v in zip(self.tps, weighted)}
        rois, masks = {}, {}
        for tp, dz in zip(self.tps, medians):
            # Eleven retained ROIs and one rejected outlier. Including the
            # outlier would move the median by half a plane.
            rois[tp] = np.zeros((12, 7))
            rois[tp][:, 1] = dz + np.r_[np.arange(-5, 6), 100.]
            keep = np.arange(12) < 11
            masks[tp] = (keep, keep, keep)
        result = dc.adaptive_z_drift(self.tps, self.ref, self.raw, self.low,
                                     self.spread, rois, masks, 120.)
        json.dumps(result[2], allow_nan=False)
        return result

    def test_smooth_field_preserves_original_weighted_polynomial(self):
        self.low['TP004'] = (True, False, False)
        values, sources, qc = self.fit(
            [0, .2, .3, .4, 80, .6, .7], [0, .1, .2, .4, 90, .5, .8])
        expected, labels, coeffs, degree = dc.smooth_z_polynomial(
            self.tps, self.raw, self.low, self.ref, dc.Z_POLY_DEGREE)
        self.assertEqual(values, expected)
        self.assertEqual(sources, labels)
        self.assertEqual(sources['TP004'], 'poly_interp')
        self.assertEqual(qc['method'], 'polynomial')
        self.assertEqual(qc['polynomial_degree'], degree)
        self.assertEqual(qc['polynomial_coefficients_px'], coeffs.tolist())
        self.assertEqual(qc['jumps'], [])

    def test_signed_jumps_use_equal_weights_and_reuse_the_retained_pool(self):
        medians = [0, -8, -7, -6, 4, 4, 3]
        values, sources, qc = self.fit(medians, weighted=[0, 0, 0, 0, 1, 1, 1])
        self.assertEqual(qc['method'], 'direct_median')
        self.assertIsNone(qc['polynomial_degree'])
        self.assertEqual(qc['jump_threshold_nm'], 360.)
        self.assertEqual(qc['jumps'], [
            dict(from_tp='TP000', to_tp='TP001', delta_nm=-960.),
            dict(from_tp='TP003', to_tp='TP004', delta_nm=1200.),
        ])
        self.assertEqual(values, dict(zip(self.tps, medians)))
        self.assertEqual(sources[self.ref], 'reference')
        self.assertEqual(sources['TP004'], 'direct_median')
        row = qc['timepoints']['TP004']
        self.assertEqual(row['n_kept'], 11)
        self.assertEqual(row['raw_nm'], 120.)
        self.assertEqual(row['applied_nm'], 480.)

    def test_pass_two_rejects_outlier_and_preserves_a_step_despite_fit_weights(self):
        # An unusually small fit error pulls the weighted estimate one plane
        # below the median. The last ROI is an outlier at every non-reference TP.
        ids = range(12)
        shifts = [0, 0, 0, 8, 8, 8, 8]
        offsets = [-1.] * 4 + [0.] * 3 + [1.] * 4 + [50.]
        positions = {}
        for tp, step in zip(self.tps, shifts):
            for i in ids:
                dz = 0. if tp == self.ref else step + offsets[i]
                positions[i, tp] = (10 + dz, 300., 400., .001 if i == 0 else .1, .1, .1)
        raw, counts, spread, rois, masks = dc.estimate_drift_pass(
            positions, ids, self.tps, self.ref, dc.MAD_K, dc.MIN_KEPT_ROIS, True)
        low = dc.flag_low_confidence(counts, spread, self.tps,
                                     dc.LOW_CONF_NKEPT_FRAC, dc.LOW_CONF_SPREAD_MULT)
        values, _, qc = dc.adaptive_z_drift(
            self.tps, self.ref, raw, low, spread, rois, masks, 100.)
        self.assertEqual(raw['TP003'][dc.AXIS_Z], 7.)
        self.assertEqual(qc['timepoints']['TP003']['n_kept'], 11)
        self.assertEqual(values, dict(zip(self.tps, shifts)))

    def test_missing_and_low_confidence_do_not_create_jumps(self):
        self.low['TP002'] = (True, False, False)
        values, sources, qc = self.fit(
            [0, 8, -90, 9, 10, 11, -90], [0, 8, -90, np.nan, 10, 11, np.nan])
        self.assertEqual(len(qc['jumps']), 1)
        self.assertEqual(sources['TP002'], 'interpolated')
        self.assertTrue(qc['timepoints']['TP002']['low_confidence'])
        self.assertAlmostEqual(values['TP002'], 8 + 2/3)
        self.assertAlmostEqual(values['TP003'], 8 + 4/3)
        self.assertIsNone(qc['timepoints']['TP003']['raw_nm'])
        self.assertEqual(sources['TP006'], 'nearest')
        self.assertEqual(values['TP006'], 11.)

    def test_no_step_inferred_across_missing_tp_numbers_or_at_exact_limit(self):
        self.tps.remove('TP002')
        _, _, qc = self.fit([0, 3, 20, 20, 20, 20])
        self.assertEqual(qc['method'], 'polynomial')

    def test_reference_and_unreliable_spreads_do_not_set_the_scale(self):
        self.low['TP006'] = (True, False, False)
        for tp, sigma in zip(self.tps[1:], [1, 2, 3, 4, 5, 100]):
            self.spread[tp] = (sigma, 0., 0.)
        _, _, qc = self.fit([0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(qc['median_spread_nm'], 360.)

    def test_reference_alone_cannot_define_a_correction(self):
        with self.assertRaisesRegex(RuntimeError, 'no reliable'):
            self.fit([0] + [np.nan] * 6)


if __name__ == '__main__':
    unittest.main()
