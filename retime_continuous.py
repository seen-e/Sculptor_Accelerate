"""Continuous joint limits, forward feasible-side bisection and backward cut feedback.

Variables in half-plane constraints are x=sdot_k**2 and y=sdot_(k+1)**2.
For a fixed x, maximizing y is exactly maximizing u=(y-x)/(2*ds).
Polynomial extrema are checked over each complete interval, not just samples.
"""
from math import comb
import numpy as np
from numpy.polynomial import Polynomial

from retime_extrema import path_polynomials, polynomial_pieces

TOL = 2e-8
GEOM_TOL = 2e-13


class ContinuousPlanningError(ValueError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details or {}


def roots_inside(p):
    coef = np.asarray(p.coef, dtype=float)
    scale = np.max(abs(coef), initial=0.)
    if scale < 1e-30:
        return []
    q = Polynomial(coef/scale).trim(tol=2e-14)
    return [float(z.real) for z in q.roots() if abs(z.imag) < 1e-8 and 0 < z.real < 1]


def bernstein_bound(p):
    c = p.coef
    n = len(c)-1
    b = [sum(c[k]*comb(i, k)/comb(n, k) for k in range(i+1)) for i in range(n+1)]
    return max(abs(v) for v in b)


def bernstein_coefficients(c):
    n = len(c)-1
    return np.array([sum(c[k]*comb(i, k)/comb(n, k) for k in range(i+1)) for i in range(n+1)])


class Interval:
    def __init__(self, path, left, right, pieces, velocity, acceleration):
        self.path, self.left, self.right = path, left, right
        self.ds = right-left
        self.v, self.a = np.asarray(velocity), np.asarray(acceleration)
        self.pieces = []
        self._rows = None
        self.candidate_cache = {}
        self.cuts = [(left, j, 'a') for j in range(6)] + [(right, j, 'a') for j in range(6)]
        for a, b, qs in pieces:
            if b <= left or a >= right:
                continue
            lo, hi = max(left, a), min(right, b)
            substitute = Polynomial([(lo-a)/(b-a), (hi-lo)/(b-a)])
            q = [p(substitute) for p in qs]
            p1 = [p.deriv(1)/(hi-lo) for p in q]
            p2 = [p.deriv(2)/(hi-lo)**2 for p in q]
            offset = Polynomial([lo-left, hi-lo])
            cached = []
            for j in range(6):
                ax = p2[j]*(1-offset/self.ds)-p1[j]/(2*self.ds)
                ay = p2[j]*offset/self.ds+p1[j]/(2*self.ds)
                degree = max(len(ax.coef), len(ay.coef))
                cx = np.pad(ax.coef, (0, degree-len(ax.coef)))
                cy = np.pad(ay.coef, (0, degree-len(ay.coef)))
                cached.append((p1[j].coef, bernstein_bound(p1[j]), cx, cy,
                               bernstein_coefficients(cx), bernstein_coefficients(cy)))
            self.pieces.append((lo, hi, cached))

    def oracle(self, x, y, full=False):
        """Return actual extrema that violate limits; Bernstein bounds only certify passes."""
        u = (y-x)/(2*self.ds)
        failures, peaks = [], dict(v=0., a=0.)
        for lo, hi, cached in self.pieces:
            xlo, xhi = x+2*u*(lo-self.left), x+2*u*(hi-self.left)
            for j in range(6):
                p1, p1bound, cx, cy, bx, by = cached[j]
                ap = None
                if full or np.max(abs(x*bx+y*by)) > self.a[j]*(1+TOL):
                    ap = Polynomial(x*cx+y*cy)
                    z = np.array([0., 1., *roots_inside(ap.deriv())])
                    vals = abs(ap(z))/self.a[j]
                    k = int(vals.argmax())
                    peaks['a'] = max(peaks['a'], float(vals[k]))
                    if vals[k] > 1+TOL:
                        failures.append(dict(s=float(lo+(hi-lo)*z[k]), joint=j, kind='a', ratio=float(vals[k])))
                # d(v^2)/ds = 2 Q' (Q'' x + Q' u), since dx/ds=2u.
                # Roots of Q' itself have v=0 and cannot increase the maximum.
                safe_v = p1bound**2*max(xlo, xhi)
                if full or safe_v > self.v[j]**2*(1+TOL):
                    stationary = Polynomial(x*cx+y*cy) if ap is None else ap
                    z = np.array([0., 1., *roots_inside(stationary)])
                    vals = abs(np.polynomial.polynomial.polyval(z, p1))*np.sqrt(np.maximum(xlo+(xhi-xlo)*z, 0))/self.v[j]
                    k = int(vals.argmax())
                    peaks['v'] = max(peaks['v'], float(vals[k]))
                    if vals[k] > 1+TOL:
                        failures.append(dict(s=float(lo+(hi-lo)*z[k]), joint=j, kind='v', ratio=float(vals[k])))
        return failures, peaks

    def add(self, violations):
        added = 0
        for f in violations:
            cut = f['s'], f['joint'], f['kind']
            if not any(j == cut[1] and kind == cut[2] and abs(t-cut[0]) < 1e-11
                       for t, j, kind in self.cuts):
                self.cuts.append(cut)
                added += 1
        if added:
            self._rows = None
        return added

    def rows(self):
        if self._rows is not None:
            return self._rows
        G, h = [], []
        for t, j, kind in self.cuts:
            r = (t-self.left)/self.ds
            p = float(self.path(t, 1)[j])
            if kind == 'a':
                q = float(self.path(t, 2)[j])
                row = np.array([(1-r)*q-p/(2*self.ds), r*q+p/(2*self.ds)])/self.a[j]
                G.extend([row, -row]); h.extend([1., 1.])
            else:
                G.append(np.array([1-r, r])*(p/self.v[j])**2); h.append(1.)
        self._rows = np.asarray(G), np.asarray(h)
        return self._rows


def project_range(G, h):
    """Bounded 2-D half-plane intersection, with normalized rows for conditioning."""
    scale = np.max(abs(G), axis=1)
    if np.any((scale < 1e-18) & (h < -GEOM_TOL)):
        return None
    use = scale >= 1e-18
    G, h = G[use]/scale[use, None], h[use]/scale[use]
    i, j = np.triu_indices(len(h), 1)
    det = G[i, 0]*G[j, 1]-G[i, 1]*G[j, 0]
    use = abs(det) > 1e-13
    i, j, det = i[use], j[use], det[use]
    x = (h[i]*G[j, 1]-G[i, 1]*h[j])/det
    y = (G[i, 0]*h[j]-h[i]*G[j, 0])/det
    pts = np.stack([x, y], axis=1)
    valid = np.all(pts@G.T <= h+GEOM_TOL*(1+abs(h)), axis=1)
    if not valid.any():
        return None
    return float(x[valid].min()), float(x[valid].max())


class ContinuousSolver:
    def __init__(self, path, grid, velocity, acceleration, fixed_start, fixed_end, u_tol=1e-3):
        if not np.isfinite(u_tol) or u_tol < 0:
            raise ValueError('bisection u tolerance must be finite and nonnegative')
        self.u_tol = float(u_tol)
        self.path, self.s = path, np.asarray(grid)
        self.v, self.a = np.asarray(velocity), np.asarray(acceleration)
        polys, corrections = path_polynomials(path)
        pieces = list(polynomial_pieces(polys, corrections, grid[0], grid[-1]))
        self.intervals = []
        cursor = 0
        for left, right in zip(grid[:-1], grid[1:]):
            while pieces[cursor][1] <= left and cursor+1 < len(pieces): cursor += 1
            stop = cursor
            while stop < len(pieces) and pieces[stop][0] < right: stop += 1
            self.intervals.append(Interval(path, left, right, pieces[cursor:stop], velocity, acceleration))
        self.fixed_start, self.fixed_end = fixed_start, fixed_end
        self.stats = dict(backward_passes=0, forward_checks=0, bisection_steps=0,
                          local_feasible_searches=0, added_constraints=0, fallback_count=0,
                          bisection_u_early_stops=0, candidate_cache_hits=0, candidate_warm_starts=0)

    def bounds(self, cap):
        p = abs(self.path(self.s, 1))
        with np.errstate(divide='ignore'):
            hi = np.minimum(cap**2, np.min((self.v/p)**2, axis=1))
        lo = np.full(len(self.s), 1e-10)
        for k, fixed in [(0, self.fixed_start), (-1, self.fixed_end)]:
            if fixed:
                if hi[k] < 1-1e-10:
                    raise ContinuousPlanningError('protected boundary violates velocity or multiplier limit', dict(s=float(self.s[k])))
                lo[k] = hi[k] = 1.
        return lo, hi

    @staticmethod
    def local_range(G, h, x, low, high):
        original_low, original_high = low, high
        rhs, b = h-G[:, 0]*x, G[:, 1]
        zero = abs(b) < 1e-14
        if np.any(rhs[zero] < -2e-9): return None
        pos, neg = b > 1e-14, b < -1e-14
        low = max(low, np.max(rhs[neg]/b[neg], initial=-np.inf))
        high = min(high, np.min(rhs[pos]/b[pos], initial=np.inf))
        if low > high:
            # A tiny normalized row residual can become a much larger y gap
            # when its coefficient is close to zero. Judge roundoff in the
            # original normalized constraints, never by y-gap alone.
            y = float(np.clip((low+high)/2, original_low, original_high))
            if np.any(G[:, 0]*x+G[:, 1]*y > h+TOL*.01):
                return None
            low = high = y  # The continuous oracle still checks this candidate.
        return float(low), float(high)

    def candidate(self, interval, x, low, high, maximize):
        """Find a feasible anchor, then bisect toward the fastest endpoint (largest u)."""
        key = (float(x), float(low), float(high), bool(maximize), self.u_tol)
        if key in interval.candidate_cache:
            self.stats['candidate_cache_hits'] += 1
            return interval.candidate_cache[key]
        def remember(y):
            # Only cache verified successes. Physical path/limits are immutable;
            # later cuts merely describe those same constraints more precisely.
            if len(interval.candidate_cache) >= 8:
                interval.candidate_cache.pop(next(iter(interval.candidate_cache)))
            interval.candidate_cache[key] = y
            return y
        def check(y):
            self.stats['forward_checks'] += 1
            bad, _ = interval.oracle(x, y)
            if bad:
                self.stats['added_constraints'] += interval.add(bad)
            return not bad
        target = high if maximize else low
        if check(target): return remember(target)
        bad_end = target
        anchor = None
        # Nearby searches can have slightly different ranges or starting x.
        # Recheck a previous candidate under the CURRENT x before reusing it.
        previous_candidates = [v for v in interval.candidate_cache.values() if low <= v <= high]
        if previous_candidates:
            y = max(previous_candidates) if maximize else min(previous_candidates)
            if check(y):
                anchor = y
                self.stats['candidate_warm_starts'] += 1
        for _ in range(64):
            if anchor is not None: break
            G, h = interval.rows()
            bounds = self.local_range(G, h, x, low, high)
            if bounds is None: return None
            low, high = bounds
            y = ((np.sqrt(max(0., low))+np.sqrt(max(0., high)))/2)**2
            self.stats['local_feasible_searches'] += 1
            if check(y):
                anchor = y
                break
        if anchor is None: return None
        # At a fixed starting x all continuous constraints are affine in y,
        # hence the feasible set is an interval. A feasible/infeasible bracket
        # makes bisection valid, even when blindly decreasing u would be wrong.
        previous_trial = None
        for _ in range(48):
            if abs(bad_end-anchor) <= 1e-9*(1+abs(anchor)): break
            # A known feasible/infeasible bracket narrower than u_tol is an
            # even stronger stopping condition than consecutive-trial distance.
            if self.u_tol > 0 and abs(bad_end-anchor)/(2*interval.ds) < self.u_tol:
                self.stats['bisection_u_early_stops'] += 1
                break
            # Bisect the next-node multiplier, rather than its square.
            trial = ((np.sqrt(max(0., bad_end))+np.sqrt(max(0., anchor)))/2)**2
            self.stats['bisection_steps'] += 1
            if check(trial): anchor = trial
            else: bad_end = trial
            # Compare successive trial u values, not successive feasible anchors:
            # the latter can stay unchanged while an infeasible trial is rejected.
            if previous_trial is not None and self.u_tol > 0:
                delta_u = abs(trial-previous_trial)/(2*interval.ds)
                if delta_u < self.u_tol:
                    self.stats['bisection_u_early_stops'] += 1
                    break
            previous_trial = trial
        return remember(anchor)  # Never return the unverified/infeasible side.

    def solve(self, cap, maximize=True):
        lower, upper = self.bounds(cap)
        for restart in range(256):
            self.stats['backward_passes'] += 1
            klo, khi = lower.copy(), upper.copy()
            for k in range(len(self.intervals)-1, -1, -1):
                G, h = self.intervals[k].rows()
                G = np.vstack([G, [[1, 0], [-1, 0], [0, 1], [0, -1]]])
                h = np.r_[h, upper[k], -lower[k], khi[k+1], -klo[k+1]]
                bounds = project_range(G, h)
                if bounds is None:
                    raise ContinuousPlanningError('backward constraints are infeasible; no fallback emitted',
                                                  dict(interval=k, s=[float(self.s[k]), float(self.s[k+1])], restart=restart))
                klo[k], khi[k] = max(lower[k], bounds[0]), min(upper[k], bounds[1])
            x = np.empty(len(self.s)); x[0] = khi[0] if maximize else klo[0]
            failed = False
            cuts_before = self.stats['added_constraints']
            for k, interval in enumerate(self.intervals):
                G, h = interval.rows()
                bounds = self.local_range(G, h, x[k], klo[k+1], khi[k+1])
                y = None if bounds is None else self.candidate(interval, x[k], *bounds, maximize)
                if y is None:
                    failed = True
                    break
                x[k+1] = y
            if not failed:
                self.verify(x)
                return x
            if self.stats['added_constraints'] == cuts_before:
                raise ContinuousPlanningError('no locally feasible multiplier change; backward refresh made no progress',
                                              dict(interval=k, s=[float(self.s[k]), float(self.s[k+1])], restart=restart,
                                                   maximize=maximize, x=float(x[k]), next_range=[float(klo[k+1]),float(khi[k+1])],
                                                   local_range=bounds, stats=self.stats.copy()))
        raise ContinuousPlanningError('continuous constraint refinement reached iteration limit',
                                      dict(**self.stats, interval=k, s=[float(self.s[k]),float(self.s[k+1])],
                                           maximize=maximize))

    def verify(self, x):
        peak = dict(v=0., a=0.)
        for k, interval in enumerate(self.intervals):
            bad, values = interval.oracle(x[k], x[k+1], full=True)
            if bad:
                raise ContinuousPlanningError('final continuous extrema verification failed', dict(interval=k, violations=bad))
            peak = {key: max(peak[key], values[key]) for key in peak}
        return peak


def plan_continuous(path, s, velocity, acceleration, cap, fixed_start, fixed_end, fps, u_tol=1e-3):
    solver = ContinuousSolver(path, s, velocity, acceleration, fixed_start, fixed_end, u_tol)
    fast = solver.solve(cap)
    def duration(x):
        return float(np.sum(2*np.diff(s)/(np.sqrt(x[:-1])+np.sqrt(x[1:]))))
    duration_fast = duration(fast)
    intervals = max(1, int(np.ceil(duration_fast*fps)))
    target = intervals/fps
    x = fast
    if target-duration_fast > 1e-11:
        # Time alignment is a convex blend of two continuously feasible squared-
        # speed profiles, preserving fixed boundary speeds exactly; no global c.
        slow = solver.solve(cap, maximize=False)
        if duration(slow) < target-1e-10:
            raise ContinuousPlanningError('cannot align output FPS while retaining hard boundary constraints')
        low, high = 0., 1.
        for _ in range(64):
            alpha = (low+high)/2
            if duration((1-alpha)*fast+alpha*slow) < target: low = alpha
            else: high = alpha
        x = (1-high)*fast+high*slow
    peaks = solver.verify(x)
    if fixed_start and abs(x[0]-1) > 1e-9 or fixed_end and abs(x[-1]-1) > 1e-9:
        raise ContinuousPlanningError('fixed boundary speed changed during time alignment')
    path.continuous_audit = dict(**solver.stats, peak_velocity_ratio_to_margin=peaks['v'],
                                peak_acceleration_ratio_to_margin=peaks['a'], passed=True,
                                relative_limit_tolerance=TOL, bisection_u_tol=solver.u_tol, duration_s=duration(x),
                                grid_s=np.asarray(s).tolist(), x=x.tolist(),
                                u=(np.diff(x)/(2*np.diff(s))).tolist())
    return np.asarray(s), x, np.diff(x)/(2*np.diff(s)), intervals, 1., 0, 0
