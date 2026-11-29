"""Sparse input contract, protection joins, sampling/dwell separation and baseline parity."""
import contextlib
import io
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from retime_sparse import SegmentPath, select_frames, validate_fit_fps


def engine(fit_fps, *extra):
    with patch.object(sys, 'argv', ['retime_lerobot.py', '--no-config', '--src', 'unused',
                                  '--fit-fps', str(fit_fps), '--no-dwell-cut', *extra]):
        return runpy.run_path(str(ROOT/'retime_lerobot.py'), run_name='sparse_test')


def trajectory(n=180):
    t = np.arange(n)/30.
    state = np.zeros((n, 30), dtype=float)
    state[:, :6] = t[:, None]*np.array([.02, .01, .005, .01, .01, .01])
    state[:, 14:20] = np.array([.02, .01, .005, .01, .01, .01])
    action = np.zeros((n, 10))
    action[:, :6] = np.vstack([state[1:, :6], state[-1:, :6]])
    return state, action


class FitFPSTests(unittest.TestCase):
    def test_parameter_domain(self):
        for bad in [0, -2, 31, np.inf, np.nan]:
            with self.subTest(value=bad), self.assertRaises(ValueError):
                validate_fit_fps(bad, 30)
        self.assertFalse(validate_fit_fps(-1, 30))
        self.assertFalse(validate_fit_fps(30, 30))
        self.assertTrue(validate_fit_fps(5, 30))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            engine(0)

    def test_equal_fps_is_bitwise_legacy(self):
        state, action = trajectory()
        a = engine(-1)['retime_episode'](state, action, 30.)
        b = engine(30)['retime_episode'](state, action, 30.)
        for key in a:
            if key == 'report':
                self.assertEqual(a[key], b[key])
            else:
                np.testing.assert_array_equal(a[key], b[key])

    def test_requested_boundary_example_and_grid(self):
        m = engine(3)
        fn = m['retime_episode']
        state, action = trajectory(151)
        with patch.dict(fn.__globals__, protected_windows=lambda *a: ([], [(0, 100), (117, 124)])):
            r = fn(state, action, 30.)
        moves = [s for s in r['fit_audit']['segments'] if s['kind'] == 'move']
        self.assertEqual(moves[0]['input_original_frames'], [100, 110, 117])
        self.assertEqual(moves[1]['input_original_frames'], [124, 134, 144, 150])
        expected = np.r_[np.linspace(100/30, 110/30, 4, endpoint=False),
                         np.linspace(110/30, 117/30, 4, endpoint=False), 117/30]
        np.testing.assert_allclose(moves[0]['grid_s'], expected, atol=1e-12)
        np.testing.assert_array_equal(r['orig_frame'][r['protected']], np.r_[np.arange(101), np.arange(117, 125)])
        np.testing.assert_array_equal(r['state'][r['protected']], state[r['orig_frame'][r['protected']]].astype(np.float32))
        for boundary in [100, 117, 124]:
            self.assertEqual(np.count_nonzero(np.isclose(r['src_t'], boundary/30, atol=1e-12, rtol=0)), 1)
        for move in moves:
            for fixed, x in [(move['fix_start'], move['x'][0]), (move['fix_end'], move['x'][-1])]:
                if fixed:
                    self.assertAlmostEqual(x, 1., places=10)
        self.assertTrue(np.all(r['sampling_map']['dwell_kept'][r['orig_frame']]))
        self.assertFalse(r['in_cut'].any())
        self.assertTrue(r['sampling_map']['dwell_kept'].all())

    def test_images_match_original_fps_without_changing_sparse_fit(self):
        state, action = trajectory()
        times = np.arange(len(state))/30.
        r = engine(5)['retime_episode'](state, action, 30., source_time_s=times)
        expected = [np.flatnonzero(abs(times-t) <= min(abs(times-t))+1e-12)[0]
                    for t in r['src_t']]
        np.testing.assert_array_equal(r['orig_frame'], expected)
        self.assertTrue((~r['sampling_map']['fit_kept'][r['orig_frame']]).any())
        self.assertLessEqual(r['report']['image_offset_max_s'], 1/60+1e-12)
        self.assertLess(len(r['fit_audit']['segments'][0]['input_original_frames']), len(state)/2)

    def test_discarded_joint_angles_cannot_enter_segment_fit(self):
        m = engine(5)
        fn = m['retime_episode']
        state, action = trajectory()
        with patch.dict(fn.__globals__, protected_windows=lambda *a: ([], [])):
            before = fn(state, action, 30.)
            changed = state.copy()
            changed[~before['sampling_map']['fit_kept'], :6] += 10
            after = fn(changed, action, 30.)
        np.testing.assert_array_equal(before['state'], after['state'])
        self.assertEqual(before['fit_audit'], after['fit_audit'])

    def test_non_divisor_uses_real_time_and_local_phase(self):
        times = np.arange(70)/30.
        indices = select_frames(np.arange(7, 53), times, 7)
        self.assertEqual(indices[:5].tolist(), [7, 11, 16, 20, 24])
        self.assertEqual(indices[-1], 52)
        state, action = trajectory(70)
        r = engine(7)['retime_episode'](state, action, 30., source_time_s=times)
        seg = r['fit_audit']['segments'][0]
        np.testing.assert_array_equal(seg['input_source_time_s'], times[seg['input_original_frames']])
        self.assertEqual(len(seg['grid_s']), (len(seg['input_original_frames'])-1)*4+1)
        self.assertGreater(len(np.unique(np.round(np.diff(seg['grid_s']), 10))), 1)

    def test_short_segments_and_single_point(self):
        for count in [2, 3, 4]:
            times = np.arange(count)*.2
            q = np.tile(np.sin(times)[:, None], (1, 6))
            path = SegmentPath(times, q, .0001, .5)
            np.testing.assert_allclose(path(times), q, atol=1e-12)
            self.assertTrue(np.isfinite(path(times, 2)).all())
        state, action = trajectory(1)
        action[:] = .123
        r = engine(5)['retime_episode'](state, action, 30.)
        np.testing.assert_array_equal(r['state'], state.astype(np.float32))
        np.testing.assert_array_equal(r['action'], action.astype(np.float32))
        self.assertEqual(r['orig_frame'].tolist(), [0])

    def test_dwell_indices_are_separate_and_cut_endpoints_retained(self):
        m = engine(5)
        fn = m['retime_episode']
        state, action = trajectory(90)
        # A true stationary dwell from 24 through 48; keep its endpoints separately.
        state[24:49, :6] = state[24, :6]
        state[49:, :6] -= 24/30*np.array([.02, .01, .005, .01, .01, .01])
        kept = np.r_[np.arange(25), np.arange(48, 90)]
        with patch.dict(fn.__globals__, protected_windows=lambda *a: ([], []),
                        find_dwells=lambda *a: (kept, [(24, 48)])):
            r = fn(state, action, 30.)
        sm = r['sampling_map']
        self.assertFalse(sm['dwell_kept'][25:48].any())
        self.assertTrue(sm['fit_kept'][[24, 48]].all())
        self.assertTrue(sm['dwell_kept'][1] and not sm['fit_kept'][1])
        self.assertAlmostEqual(sm['planning_time_s'][48]-sm['planning_time_s'][24], 1/30)
        self.assertEqual(r['report']['dwell_removed_frames'], 23)
        self.assertTrue(sm['dwell_kept'][r['orig_frame']].all())
        self.assertTrue(np.all((r['src_t'][r['in_cut']] > 24/30) & (r['src_t'][r['in_cut']] < 48/30)))


if __name__ == '__main__':
    unittest.main()
