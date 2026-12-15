"""Final quality stage: data joins, mean reliability and raw-image SNR."""
import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'pipeline'))
import walk_quality as wq
import walk_snr as snr

spec = importlib.util.spec_from_file_location('quality_test_driver', ROOT / 'pipeline.py')
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


class WalkQualityTests(unittest.TestCase):
    def test_mean_not_product_and_excluded_repeat(self):
        model = wq.Model.__new__(wq.Model)
        model.loci = ['TP000', 'TP001']
        model.q_of = lambda spot: spot['q']
        cell = {'TP000': {'q': .1}, 'TP001': {'q': .5}, 'TP002': {'q': 1.}}
        self.assertAlmostEqual(model.chance(cell), .7)
        self.assertAlmostEqual(model.chance(cell, exclude={'TP001'}), .9)

    def test_model_does_not_learn_from_partial_walks(self):
        walks = {}
        for i in range(110):
            spot = dict(x=0., y=0., z=0., ex=1., ey=1., ez=1., failed=False,
                        width_off=False, intensity=100.)
            walks[('Location-A', str(i))] = {'TP000': dict(spot), 'TP002': dict(spot)}
        with self.assertRaisesRegex(ValueError, 'only 0 clean repeat pairs'):
            wq.Model(walks, ['TP000', 'TP001'], 'TP000', 'TP002')

    def test_raw_snr_definition_and_missing_values(self):
        stack = np.full((5, 25, 25), 100., dtype=float)
        # Mean background 100, nonzero known sample variance.
        yy, xx = np.mgrid[-8:9, -8:9]
        ann = (xx*xx + yy*yy >= 25) & (xx*xx + yy*yy <= 64)
        n = int(ann.sum()) * 3
        background = np.resize([90., 110.], n).reshape(3, -1)
        cube = stack[1:4, 4:21, 4:21]
        cube[:, ann] = background
        stack[1:4, 11:14, 11:14] = 150.
        value, status = snr.spot_snr(stack, [12, 12, 2])
        self.assertEqual(status, 'ok')
        self.assertAlmostEqual(value, 50 / background.std(ddof=1))
        self.assertEqual(snr.spot_snr(stack, [2, 12, 2])[1], 'edge_crop')
        self.assertEqual(snr.spot_snr(stack, [12, 12, np.nan])[1], 'nonfinite_center')
        self.assertEqual(snr.spot_snr(np.ones_like(stack), [12, 12, 2])[1], 'zero_background_sd')
        stack[1:4, 11:14, 11:14] = 50.
        self.assertLess(snr.spot_snr(stack, [12, 12, 2])[0], 0)

    def test_percentile_reference_ties_and_unavailable(self):
        values = dict(a=1., b=2., c=2., d=3., outside=100., missing=np.nan)
        scores, count = snr.percentile_scores(values, {'a', 'b', 'c', 'd', 'missing'})
        self.assertEqual(count, 4)
        self.assertEqual(scores, dict(a=0., b=.5, c=.5, d=1., outside=1.))
        self.assertEqual(snr.percentile_scores(values, set())[0], {})

    def test_agreement_uses_prefilter_cells_and_handles_constant_snr(self):
        walks, measured = {}, {}
        loci = ['TP000', 'TP001']
        for i, distance in enumerate([10, 30, 300, 400]):
            key = ('Location-A', str(i))
            walks[key] = {'TP000': dict(x=0, y=0, z=0), 'TP001': dict(x=200, y=0, z=0),
                          'TP002': dict(x=0, y=0, z=distance)}
            for tp in loci:
                measured[(key, tp)] = 10.
            measured[(key, 'TP002')] = 999.  # Must not enter MedianSNR.
        # Analysis membership excludes both disagreeing cells; training must not.
        metrics, info = snr.summarize(walks, loci, 'TP000', 'TP002', measured,
                                      {('Location-A', '0'), ('Location-A', '1')}, 100.)
        self.assertEqual(info['training_available'], 4)
        self.assertEqual(len(info['groups']), 1)
        for values in metrics.values():
            self.assertEqual(values['MedianSNR'], 10.)
            self.assertEqual(values['SNRAgreementScore'], .5)
            self.assertEqual(values['SNRPercentile'], .5)
        self.assertEqual(metrics[('Location-A', '3')]['RepeatSeparation3D_nm'], 400.)
        measured[(('Location-A', '0'), 'TP001')] = np.nan
        metrics, _ = snr.summarize(walks, loci, 'TP000', 'TP002', measured, set(), None)
        self.assertTrue(np.isnan(metrics[('Location-A', '0')]['MedianSNR']))
        self.assertNotIn('SNRAgreementScore', metrics[('Location-A', '1')])

    def test_dat_sequential_and_interleaved_and_tiff_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = np.arange(3 * 2 * 3 * 20 * 20, dtype=np.uint16).reshape(3, 2, 3, 20, 20)
            for interleaved in (False, True):
                loc = f'Location-{interleaved}'
                raw = root / loc / 'Raw Images'
                raw.mkdir(parents=True)
                config = dict(value=dict(Image=dict(RecordDimX=20, RecordDimY=20),
                                         Recording=dict(NumProbesImaging=2, NumZPos=3, NumTimepoints=3,
                                                        ZStackMode='interleaved' if interleaved else 'sequential')))
                (raw / 'data.json').write_text(json.dumps(config))
                frames = expected.transpose(0, 2, 1, 3, 4) if interleaved else expected
                frames.tofile(raw / '000.dat')
                got = dict(snr._stacks(root, loc, 'dat', {'TP001'}))
                np.testing.assert_array_equal(got['TP001'], expected[1, 0])
            for output in ('', 'output'):
                loc = 'Location-tiff-' + str(bool(output))
                path = root / loc / output / 'probe_0'
                path.mkdir(parents=True)
                tifffile.imwrite(path / 'TP001_CYC000.tif', expected[1, 0], photometric='minisblack')
                got = dict(snr._stacks(root, loc, 'tiff', {'TP001'}))
                np.testing.assert_array_equal(got['TP001'], expected[1, 0])

    def test_successful_model_and_snr_stage_without_raw_data_rerun(self):
        """Exercise the real optimizer, grouping, and both writers on small fixtures."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); loc = 'Location-A'
            rng = np.random.default_rng(42)
            local_rows, merged_rows, measured = [], [], {}
            for i in range(120):
                key = (loc, str(i))
                delta = rng.normal(0, 10, 3)
                for tp, xyz in zip(('TP000', 'TP001', 'TP002'),
                                   ([0., 0., 0.], [200., 0., 0.], delta)):
                    local_rows.append(dict(tp=tp, WalkID=str(i), x_nm=xyz[0], y_nm=xyz[1], z_nm=xyz[2],
                                           x_raw=12, y_raw=12, z_raw=2, x_err=.1, y_err=.1, z_err=.1,
                                           sigma_x=2, sigma_y=2, sigma_z=1, amplitude=100))
                    merged_rows.append(dict(Location=loc, orig_ID=str(i), WalkID=str(i+1000), tp=tp,
                                            TraceSalvageStatus='salvaged' if i%2 else '', x_nm=xyz[0]))
                    measured[(key, tp)] = i+1.
            write_csv(root / loc / 'probe_0/localizations/localizations_640_drift_corrected.csv', local_rows)
            write_csv(root / 'merged' / wq.MERGED_FILES[0], merged_rows)
            write_csv(root / 'merged' / wq.MERGED_FILES[1], merged_rows[:60])
            with patch.object(snr, 'measure_spots', return_value=(measured, {'image_errors': {}})):
                self.assertEqual(wq.main(['--base', str(root), '--input', '/unused', '--location_prefix', 'Location-',
                                          '--tp_start', '0', '--tp_end', '1', '--repeat_pair_1based', '1', '3',
                                          '--xy_pixel_nm', '1', '--z_step_nm', '1']), 0)
            report = json.loads((root / 'merged/walk_quality.json').read_text())
            self.assertEqual(report['repeat_pairs'], 120)
            self.assertEqual(report['snr']['training_available'], 120)
            self.assertEqual(report['analysis_set_walks'], 20)
            for name in wq.MERGED_FILES:
                for row in read_csv(root / 'merged' / name):
                    self.assertTrue(all(row[c] != '' for c in wq.COLUMNS))
                    self.assertEqual(float(row['SNRAgreementScore']), 1.)

    def test_both_csvs_keep_salvaged_rows_coordinates_and_original_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = {('Location-A', '7'): {c: .25 for c in wq.COLUMNS},
                       ('Location-B', '7'): {c: .75 for c in wq.COLUMNS}}
            for j, name in enumerate(wq.MERGED_FILES):
                rows = [dict(Location=loc, orig_ID='7', WalkID=str(900-j-i), tp=tp,
                             TraceSalvageStatus='salvaged', x_nm='123.456', WalkQuality='old',
                             MedianSNR='old', WalkChanceAllLociGood='old')
                        for i, loc in enumerate(('Location-A', 'Location-B')) for tp in ('TP000', 'TP001')]
                path = root / name
                write_csv(path, rows)
                for _ in range(2):  # Idempotent rerun, no duplicate columns.
                    wq.add_columns(str(path), metrics)
                result = read_csv(path)
                self.assertEqual(len(result), len(rows))
                for old, new in zip(rows, result):
                    for col in ('Location', 'orig_ID', 'WalkID', 'tp', 'TraceSalvageStatus', 'x_nm'):
                        self.assertEqual(new[col], old[col])
                    self.assertNotIn('WalkChanceAllLociGood', new)
                    for col in wq.COLUMNS:
                        self.assertEqual(float(new[col]), metrics[(old['Location'], old['orig_ID'])][col])

    def test_end_to_end_quality_stage_with_insufficient_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); base = root / 'run'; raw = root / 'raw'
            loc = 'Field-A'; key = dict(Location=loc, orig_ID='7', WalkID='999')
            rows = []
            rng = np.random.default_rng(3)
            for ti in range(3):
                rows.append(dict(tp=f'TP{ti:03d}', WalkID='7', x_nm=ti*50, y_nm=0, z_nm=0,
                                 x_raw=12, y_raw=12, z_raw=2, x_err=.1, y_err=.1, z_err=.1,
                                 sigma_x=2, sigma_y=2, sigma_z=1, amplitude=100))
                path = raw / loc / 'probe_0'; path.mkdir(parents=True, exist_ok=True)
                stack = rng.integers(90, 110, size=(5,25,25), dtype=np.uint16)
                stack[1:4,11:14,11:14] += 50
                tifffile.imwrite(path / f'TP{ti:03d}.tif', stack, photometric='minisblack')
            write_csv(base / loc / 'probe_0/localizations/localizations_640_drift_corrected.csv', rows)
            for name in wq.MERGED_FILES:
                write_csv(base / 'merged' / name, [dict(key, tp=r['tp'], TraceSalvageStatus='salvaged') for r in rows])
            self.assertEqual(wq.main(['--base', str(base), '--input', str(raw), '--source', 'tiff',
                                      '--location_prefix', 'Field-', '--tp_start', '0', '--tp_end', '1',
                                      '--repeat_pair_1based', '1', '3', '--xy_pixel_nm', '1', '--z_step_nm', '1']), 0)
            for name in wq.MERGED_FILES:
                for r in read_csv(base / 'merged' / name):
                    self.assertEqual(r['WalkQuality'], '')
                    self.assertEqual(r['SNRAgreementScore'], '')
                    self.assertGreater(float(r['MedianSNR']), 0)
                    self.assertEqual(float(r['SNRPercentile']), .5)
                    self.assertEqual(float(r['RepeatSeparation3D_nm']), 100.)
            summary = json.loads((base / 'merged/walk_quality.json').read_text())
            self.assertEqual(summary['aggregation'], 'mean')
            self.assertEqual(summary['analysis_set_walks'], 1)

    def test_driver_calls_quality_after_merge_with_or_without_salvage(self):
        with tempfile.TemporaryDirectory() as tmp:
            for no_salvage, no_merge in ((False, False), (True, False), (False, True)):
                args = ['--input', tmp, '--output', tmp, '--source', 'tiff', '--locations', 'Location-A']
                args += ['--no-salvage'] if no_salvage else []
                args += ['--no-merge'] if no_merge else []
                calls = []
                with patch.object(driver, '_setup_work_tree'), patch.object(driver, 'process_location'), \
                     patch.object(driver, '_cleanup_tiff_symlinks'), patch.object(driver, '_copy_results'), \
                     patch.object(driver, 'run_merge', side_effect=lambda *a: calls.append('merge')), \
                     patch.object(driver, 'run_walk_quality', side_effect=lambda *a: calls.append('quality')):
                    self.assertEqual(driver.main(args), 0)
                self.assertEqual(calls, [] if no_merge else ['merge', 'quality'])
            parsed = driver.parse_args(['--input', '/raw', '--output', '/out', '--source', 'tiff'])
            with patch.object(driver, 'run_step') as step:
                driver.run_walk_quality(parsed, '/out', {})
            cmd = step.call_args.args[1]
            self.assertEqual(cmd[cmd.index('--input') + 1], '/raw')
            self.assertEqual(cmd[cmd.index('--source') + 1], 'tiff')


if __name__ == '__main__':
    unittest.main()
