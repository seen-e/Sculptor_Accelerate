"""Turning-point discovery, corrected-polynomial fidelity and grid preservation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import PPoly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retime_extrema import angle_extrema, enrich_grid, polynomial_pieces
from test_fit_fps import engine, trajectory


def make_path(functions):
    polys = [PPoly(p.coef[::-1, None], [0., 1.]) for p in functions]
    def f(t, nu=0):
        return np.stack([p(t, nu) for p in polys], axis=-1)
    f.base_polys, f.corrections = polys, []
    return f


class ExtremaTests(unittest.TestCase):
    def test_six_joint_union_and_inflection_exclusion(self):
        z = Polynomial([0., 1.])
        path = make_path([(z-.23)**2, -(z-.71)**2, (z-.23)**2,
                          (z-.4)**3, Polynomial([1.]), z])
        original = np.linspace(0, 1, 5)
        grid, audit = enrich_grid(path, original)
        np.testing.assert_allclose(grid, [0, .23, .25, .5, .71, .75, 1], atol=1e-12)
        self.assertTrue(np.isin(original, grid).all())
        self.assertEqual(audit['added_points'], 2)
        self.assertEqual([e['joint'] for e in audit['angle_extrema']], [1, 3, 2])

    def test_existing_node_is_not_moved_and_constant_has_no_roots(self):
        z = Polynomial([0., 1.])
        p = make_path([(z-.5-1e-11)**2]*6)
        grid, audit = enrich_grid(p, np.array([0., .5, 1.]))
        np.testing.assert_array_equal(grid, [0, .5, 1])
        self.assertEqual(audit['added_points'], 0)
        self.assertEqual(angle_extrema(make_path([Polynomial([2.])]*6), 0, 1), [])

    def test_corrected_final_curve_polynomials_and_roots(self):
        m = engine(-1, '--grid-extrema')
        t = np.linspace(0, 2, 61)
        q = np.stack([np.sin((j+1)*t)+.03*np.cos(17*t) for j in range(6)], axis=-1)
        base = m['base_path'](t, q)
        path = m['stretch_path'](base, t, q, 5, 54)
        for a, b, polys in polynomial_pieces(path.base_polys, path.corrections, t[5], t[54]):
            z = np.linspace(.01, .99, 7)
            for nu in range(3):
                predicted = np.stack([p.deriv(nu)(z)/(b-a)**nu for p in polys], axis=-1)
                np.testing.assert_allclose(predicted, path(a+(b-a)*z, nu), atol=1e-9, rtol=1e-9)
        grid, audit = enrich_grid(path, np.linspace(t[5], t[54], 100))
        self.assertGreater(audit['added_points'], 0)
        for e in audit['angle_extrema']:
            self.assertLess(abs(path(e['s'], 1)[e['joint']-1]), 1e-8)
        # Independent fine sign-change scan must find the same roots.
        dense = np.linspace(t[5], t[54], 30001)
        values = path(dense, 1)
        for j in range(6):
            k = np.flatnonzero(values[:-1, j]*values[1:, j] < 0)
            roots = [e['s'] for e in audit['angle_extrema'] if e['joint'] == j+1]
            self.assertEqual(len(k), len(roots))
            for index, root in zip(k, sorted(roots)):
                self.assertTrue(dense[index] <= root <= dense[index+1])

    def test_switch_does_not_change_path_or_protection(self):
        state, action = trajectory()
        t = np.arange(len(state))/30.
        state[:, :6] += .01*np.sin(3*t)[:, None]
        old, new = engine(-1), engine(-1, '--grid-extrema')
        a, b = old['base_path'](t, state[:, :6]), new['base_path'](t, state[:, :6])
        pa = old['stretch_path'](a, t, state[:, :6], 0, len(t)-1)
        pb = new['stretch_path'](b, t, state[:, :6], 0, len(t)-1)
        for nu in range(3):
            np.testing.assert_array_equal(pa(t, nu), pb(t, nu))
        self.assertEqual(old['protected_windows'](t, state, a, 30), new['protected_windows'](t, state, b, 30))
        fn = new['retime_episode']
        with patch.dict(fn.__globals__, protected_windows=lambda *a: ([], [])):
            out = fn(state, action, 30.)
        self.assertIn('grid_extrema', out['report'])

    def test_cli_disable_and_sparse_support(self):
        self.assertFalse(engine(-1, '--grid-extrema', '--no-grid-extrema')['args'].grid_extrema)
        state, action = trajectory()
        t = np.arange(len(state))/30.
        state[:, :6] = .01*np.sin(t)[:, None]
        fn = engine(5, '--grid-extrema')['retime_episode']
        with patch.dict(fn.__globals__, protected_windows=lambda *a: ([], [])):
            r = fn(state, action, 30.)
        self.assertGreater(sum(s.get('grid_extrema', {}).get('added_points', 0)
                               for s in r['fit_audit']['segments']), 0)


if __name__ == '__main__':
    unittest.main()
