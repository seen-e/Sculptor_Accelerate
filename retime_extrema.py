"""Add turning points of the final joint-angle path to an existing solver grid.

Polynomial roots are found in local coordinates [0, 1]. The path itself is never
refitted or changed. This is angle-extremum enrichment, not acceleration repair.
"""
import numpy as np
from numpy.polynomial import Polynomial


def polynomial_pieces(polys, corrections, left, right):
    """Yield (left, right, six polynomials in normalized local time)."""
    breaks = [left, right]
    for p in polys:
        breaks.extend(p.x[(p.x > left) & (p.x < right)])
    for start, sign, length, error in corrections:
        if length > 0:
            breaks.extend(t for t in [start, start+sign*length] if left < t < right)
    breaks = np.unique(breaks)
    weight = Polynomial([1., 0., 0., -10., 15., -6.])
    for a, b in zip(breaks[:-1], breaks[1:]):
        if b <= a:
            continue
        mid = (a+b)/2
        local = []
        for j, p in enumerate(polys):
            k = int(np.clip(np.searchsorted(p.x, mid, side='right')-1, 0, len(p.x)-2))
            q = Polynomial(p.c[:, k][::-1])(Polynomial([a-p.x[k], b-a]))
            for start, sign, length, error in corrections:
                if length > 0 and 0 < (mid-start)*sign/length < 1:
                    q = q + error[j]*weight(Polynomial([(a-start)*sign/length, (b-a)*sign/length]))
            local.append(q)
        yield float(a), float(b), local


def path_polynomials(path):
    """Metadata for legacy corrected callables or sparse SegmentPath objects."""
    if hasattr(path, 'base_polys'):
        return path.base_polys, path.corrections
    if hasattr(path, 'polys'):
        return path.polys, [(path.times[0], 1., path.blend, path.errors[0]),
                            (path.times[-1], -1., path.blend, path.errors[1])]
    raise ValueError('extremum grid needs polynomial metadata for the final corrected path')


def angle_extrema(path, left, right, time_tol=1e-9):
    polys, corrections = path_polynomials(path)
    candidates = [[] for _ in polys]
    pieces = list(polynomial_pieces(polys, corrections, left, right))
    for a, b, local in pieces:
        for j, q in enumerate(local):
            derivative = q.deriv()
            scale = np.max(np.abs(derivative.coef), initial=0.)
            if scale <= 64*np.finfo(float).eps*max(1., np.max(np.abs(q.coef))):
                continue  # A constant interval has no isolated turning point.
            normalized = derivative/scale
            for z in normalized.roots():
                if abs(np.imag(z)) <= 1e-8 and -1e-10 <= np.real(z) <= 1+1e-10:
                    candidates[j].append(a+(b-a)*float(np.clip(np.real(z), 0, 1)))
            for z in [0., 1.]:
                if abs(normalized(z)) <= 1e-12:
                    candidates[j].append(a+(b-a)*z)
    extrema = []
    for j, roots in enumerate(candidates):
        distinct = []
        for t in sorted(roots):
            if left+time_tol < t < right-time_tol and (not distinct or t-distinct[-1] > time_tol):
                distinct.append(t)
        bounds = [left, *distinct, right]
        for k, t in enumerate(distinct, 1):
            # Between consecutive derivative roots the sign is constant, except
            # flat intervals; do not classify a stationary inflection as a turn.
            before = float(path((bounds[k-1]+t)/2, 1)[j])
            after = float(path((t+bounds[k+1])/2, 1)[j])
            if before > 0 and after < 0:
                extrema.append(dict(s=float(t), joint=j+1, kind='maximum'))
            elif before < 0 and after > 0:
                extrema.append(dict(s=float(t), joint=j+1, kind='minimum'))
    return sorted(extrema, key=lambda e: (e['s'], e['joint']))


def enrich_grid(path, grid, time_tol=1e-9):
    """Preserve all base nodes; merge only within a documented 1 ns tolerance."""
    grid = np.asarray(grid, dtype=float)
    extrema = angle_extrema(path, grid[0], grid[-1], time_tol)
    additions = []
    for e in extrema:
        t = e['s']
        k = np.searchsorted(grid, t)
        near = grid[max(0, k-1):min(len(grid), k+1)]
        if np.min(abs(near-t), initial=np.inf) <= time_tol:
            continue
        if not additions or t-additions[-1] > time_tol:
            additions.append(t)
    result = np.sort(np.r_[grid, additions])
    return result, dict(base_grid_points=len(grid), enriched_grid_points=len(result),
                        added_points=len(additions), added_s=additions, angle_extrema=extrema,
                        merge_time_tolerance_s=time_tol, min_grid_step_s=float(np.diff(result).min()))
