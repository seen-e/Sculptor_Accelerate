"""Independent dense checks of polynomial extrema and feasible-side bisection."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, MagicMock
from concurrent.futures import Future
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.polynomial import Polynomial
from test_extrema import make_path
from test_fit_fps import engine, trajectory
from retime_continuous import ContinuousSolver, ContinuousPlanningError, plan_continuous


class ContinuousTests(unittest.TestCase):
    def test_rejected_dataset_gets_manifest_without_plot_or_export(self):
        with TemporaryDirectory() as temp:
            root = Path(temp); src = root/'source'
            (src/'meta/episodes/chunk-000').mkdir(parents=True)
            (src/'data/chunk-000').mkdir(parents=True)
            (src/'meta/info.json').write_text(json.dumps(dict(fps=30, codebase_version='v3.0',
                features={'camera':dict(dtype='video',shape=[2,2,3])})))
            pq.write_table(pa.table(dict(episode_index=[0],length=[1])),src/'meta/episodes/chunk-000/file-000.parquet')
            pq.write_table(pa.table({'episode_index':[0], 'frame_index':[0], 'task_index':[0],
                'timestamp':[0.], 'observation.state':[[0.]*30], 'action':[[0.]*10]}),src/'data/chunk-000/file-000.parquet')
            m = engine(-1, '--continuous-limits','--no-plot','--out-root',str(root/'output'))
            future = Future(); future.set_exception(ContinuousPlanningError('known infeasible segment', {'s':[0.,.1]}))
            pool = MagicMock(); pool.__enter__.return_value.submit.return_value = future
            process = m['process']
            with patch.dict(process.__globals__, ProcessPoolExecutor=lambda *a:pool):
                with self.assertRaisesRegex(RuntimeError,'no final dataset exported'):
                    process(str(src))
            self.assertFalse((root/'output/source_retime').exists())
            report = json.loads((root/'output/source_retime.partial/planning_failures.json').read_text())
            self.assertFalse(report['final_dataset_exported'])
            self.assertEqual(report['failures'][0]['details']['s'],[0.,.1])

    def test_nearly_touching_ranges_use_constraint_residual_not_speed_gap(self):
        G = np.array([[.3028708572944159, .013088559759649341],
                      [.3323533002774037, -.016749102861382602]])
        h = np.ones(2)
        x = 3.1665250499735453
        bounds = ContinuousSolver.local_range(G, h, x, 1e-10, 3.1293776542126066)
        self.assertIsNotNone(bounds)
        self.assertLess(np.max(G @ [x, bounds[0]]-h), 2e-10)
        self.assertIsNone(ContinuousSolver.local_range(G, h, x+.001, 1e-10, 3.1293776542126066))

    def test_polynomial_extrema_agree_with_independent_dense_evaluation(self):
        z = Polynomial([0., 1.])
        path = make_path([z+2*z**3-z**4, z-z**2/3, z**3, z**5, z, z*0])
        solver = ContinuousSolver(path, [0., 1.], np.ones(6), np.ones(6), False, False)
        t = np.linspace(0, 1, 100001)
        for x, y in [(.1, .7), (2., .2), (.3, .3)]:
            u = (y-x)/2
            xx = x+2*u*t
            _, peaks = solver.intervals[0].oracle(x, y, full=True)
            v = abs(path(t, 1)*np.sqrt(xx)[:, None]).max()
            a = abs(path(t, 2)*xx[:, None]+path(t, 1)*u).max()
            self.assertAlmostEqual(peaks['v'], v, places=7)
            self.assertAlmostEqual(peaks['a'], a, places=7)

    def test_bisect_towards_fastest_feasible_next_multiplier(self):
        z = Polynomial([0., 1.])
        path = make_path([z+2*z**3-z**4]+[z*0]*5)
        solver = ContinuousSolver(path, [0., 1.], np.ones(6)*100, np.ones(6), False, False, u_tol=0)
        interval = solver.intervals[0]
        x, low, high = .1, .1, .1+2/3
        self.assertFalse(interval.oracle(x, low)[0])
        self.assertTrue(interval.oracle(x, high)[0])
        y = solver.candidate(interval, x, low, high, True)
        self.assertGreater(solver.stats['bisection_steps'], 10)
        self.assertFalse(interval.oracle(x, y)[0])
        self.assertTrue(interval.oracle(x, y+1e-6)[0])
        t = np.linspace(0, 1, 100001)
        u = (y-x)/2
        self.assertLessEqual(abs(path(t, 2)*(x+2*u*t)[:, None]+path(t, 1)*u).max(), 1+3e-8)

    def test_trial_u_tolerance_reduces_work_without_returning_failed_trial(self):
        z = Polynomial([0., 1.])
        path = make_path([z+2*z**3-z**4]+[z*0]*5)
        steps = []
        for tolerance in [1e-3, 1e-6, 0]:
            solver = ContinuousSolver(path, [0., 1.], np.ones(6)*100, np.ones(6), False, False, tolerance)
            interval = solver.intervals[0]
            trials = []
            oracle = interval.oracle
            def record(x, y):
                trials.append((y-x)/(2*interval.ds))
                return oracle(x,y)
            interval.oracle = record
            y = solver.candidate(interval, .1, .1, .1+2/3, True)
            self.assertFalse(oracle(.1,y)[0])
            steps.append(solver.stats['bisection_steps'])
            if tolerance:
                self.assertEqual(solver.stats['bisection_u_early_stops'],1)
                self.assertLess(abs(trials[-1]-trials[-2]),tolerance)
            else:
                self.assertEqual(solver.stats['bisection_u_early_stops'],0)
        self.assertLess(steps[0],steps[1])
        self.assertLess(steps[1],steps[2])
        # Stop after a failed trial too, but return the previously verified anchor.
        solver = ContinuousSolver(path, [0.,1.], np.ones(6)*100,np.ones(6),False,False,u_tol=.25)
        fake = MagicMock(ds=1.)
        fake.candidate_cache = {}
        fake.oracle.side_effect = lambda x,y: ([{'s':.5}] if y>1.2 else [],{})
        fake.add.return_value = 0
        fake.rows.return_value = (np.array([[0.,1.]]),np.array([2.]))
        y = solver.candidate(fake,0.,0.,2.,True)
        self.assertGreater(fake.oracle.call_args.args[1],1.2)
        self.assertLessEqual(y,1.2)
        self.assertEqual(solver.stats['bisection_u_early_stops'],1)

    def test_repeated_identical_search_reuses_only_verified_success(self):
        z = Polynomial([0.,1.]);path=make_path([z+2*z**3-z**4]+[z*0]*5)
        solver=ContinuousSolver(path,[0.,1.],np.ones(6)*100,np.ones(6),False,False)
        interval=solver.intervals[0]
        y=solver.candidate(interval,.1,.1,.1+2/3,True)
        checks=solver.stats['forward_checks']
        self.assertEqual(solver.candidate(interval,.1,.1,.1+2/3,True),y)
        self.assertEqual(solver.stats['forward_checks'],checks)
        self.assertEqual(solver.stats['candidate_cache_hits'],1)
        self.assertFalse(interval.oracle(.1,y)[0])
        solver.candidate(interval,.1,.1,y-.01,True)
        self.assertGreater(solver.stats['forward_checks'],checks)
        # A changed starting x must be checked again, even with cached candidates.
        checks=solver.stats['forward_checks']
        changed=solver.candidate(interval,.11,.1,.1+2/3,True)
        self.assertGreater(solver.stats['forward_checks'],checks)
        self.assertIsNotNone(changed)
        self.assertFalse(interval.oracle(.11,changed)[0])

    def test_u_tolerance_validation_and_cli(self):
        z = Polynomial([0.,1.]); path = make_path([z]*6)
        for bad in [-.1, np.inf, np.nan]:
            with self.assertRaises(ValueError):
                ContinuousSolver(path,[0.,1.],np.ones(6),np.ones(6),False,False,bad)
        self.assertEqual(engine(-1)['args'].bisection_u_tol,.001)
        self.assertEqual(engine(-1,'--bisection-u-tol','.0001')['args'].bisection_u_tol,.0001)
        self.assertEqual(engine(-1,'--bisection-u-tol','0')['args'].bisection_u_tol,0)

    def test_lower_speed_can_violate_deceleration_limit(self):
        z = Polynomial([0., 1.])
        path = make_path([z]*6)
        solver = ContinuousSolver(path, [0., 1.], np.ones(6)*10, np.ones(6)*.2, False, False)
        self.assertFalse(solver.intervals[0].oracle(1., 1.)[0])
        self.assertTrue(solver.intervals[0].oracle(1., .1)[0])

    def test_fixed_boundary_and_fps_alignment_remain_feasible(self):
        z = Polynomial([0., 1.])
        path = make_path([z]*6)
        s, x, u, n, c, fallback, _ = plan_continuous(path, np.linspace(0, 1, 9),
                                                    np.ones(6)*3, np.ones(6)*2, 3., True, True, 30.)
        self.assertAlmostEqual(x[0], 1., places=10)
        self.assertAlmostEqual(x[-1], 1., places=10)
        self.assertAlmostEqual(np.sum(2*np.diff(s)/(np.sqrt(x[:-1])+np.sqrt(x[1:]))), n/30, places=10)
        self.assertEqual((c, fallback), (1., 0))
        self.assertLessEqual(path.continuous_audit['peak_acceleration_ratio_to_margin'], 1+3e-8)

    def test_infeasible_boundary_fails_without_relaxation(self):
        z = Polynomial([0., 1.])
        path = make_path([2*z]*6)
        with self.assertRaises(ContinuousPlanningError):
            plan_continuous(path, np.linspace(0, 1, 9), np.ones(6), np.ones(6), 3., True, True, 30.)

    def test_legacy_and_sparse_entrypoints(self):
        state, action = trajectory(31)
        for fps in [-1, 5]:
            m = engine(fps, '--continuous-limits')
            r = m['retime_episode'](state, action, 30.)
            self.assertGreater(len(r['state']), 1)
        self.assertFalse(engine(-1, '--continuous-limits', '--no-continuous-limits')['args'].continuous_limits)


if __name__ == '__main__':
    unittest.main()
