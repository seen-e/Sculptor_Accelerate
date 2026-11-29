"""Segment-wise real-frame sampling, fitting and retiming; legacy path stays separate."""
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline, PPoly, make_smoothing_spline
from retime_extrema import enrich_grid
from retime_continuous import plan_continuous


def validate_fit_fps(value, fps=None):
    if not np.isfinite(value) or (value != -1 and value <= 0):
        raise ValueError('--fit-fps must be -1 or a positive value no higher than source FPS')
    if fps is not None and value > fps:
        raise ValueError(f'--fit-fps {value:g} exceeds source FPS {fps:g}')
    return fps is not None and 0 < value < fps


def select_frames(candidates, source_time, fit_fps, mandatory=()):
    """Nearest real frames to a segment-local clock. Ties select the earlier frame."""
    candidates = np.asarray(candidates, dtype=np.int64)
    times = source_time[candidates]
    targets = times[0] + np.arange(int(np.floor((times[-1] - times[0]) * fit_fps)) + 1) / fit_fps
    right = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    idx = np.where(targets - times[left] <= times[right] - targets + 1e-12, left, right)
    return np.unique(np.r_[candidates[idx], candidates[0], candidates[-1], mandatory]).astype(np.int64)


class SegmentPath:
    """Serializable piecewise polynomial plus the existing quintic endpoint correction."""
    def __init__(self, times, q, lam, blend):
        self.times = np.asarray(times)
        self.q = np.asarray(q)
        self.kind = 'smoothing_spline' if len(times) >= 5 and lam > 0 else (
            'linear' if len(times) == 2 else 'cubic_interpolation')
        if self.kind == 'smoothing_spline':
            self.polys = [PPoly.from_spline(make_smoothing_spline(times, q[:, j], lam=lam))
                          for j in range(q.shape[1])]
        else:
            self.polys = [CubicSpline(times, q[:, j]) for j in range(q.shape[1])]
        half = (times[-1] - times[0]) / 2
        self.blend = min(blend, half) if blend > 0 else half
        self.errors = [q[0] - self.base(times[0]), q[-1] - self.base(times[-1])]

    def base(self, s, nu=0):
        return np.stack([p(s, nu) for p in self.polys], axis=-1)

    def __call__(self, s, nu=0):
        s = np.asarray(s, dtype=float)
        out = self.base(s, nu)
        for error, start, sign in zip(self.errors, (self.times[0], self.times[-1]), (1, -1)):
            r = (s - start) * sign / self.blend
            mask = (r >= 0) & (r < 1)
            r = np.where(mask, r, 0.)
            if nu == 0:
                w = 1 - 10*r**3 + 15*r**4 - 6*r**5
            elif nu == 1:
                w = (-30*r**2 + 60*r**3 - 30*r**4) * sign / self.blend
            elif nu == 2:
                w = (-60*r + 180*r**2 - 120*r**3) / self.blend**2
            else:
                raise ValueError('only derivatives 0, 1 and 2 are used')
            out = out + np.multiply.outer(np.where(mask, w, 0.), error)
        return out

    def export(self):
        return dict(kind=self.kind, times=self.times.tolist(), q_rad=self.q.tolist(),
                    polynomials=[dict(x=p.x.tolist(), c=p.c.tolist()) for p in self.polys],
                    blend_s=float(self.blend), endpoint_corrections_rad=np.asarray(self.errors).tolist())


def plan_segment(core, path, bp, times, fix_start, fix_end, fps):
    """Exactly subdiv subintervals per input pair; align duration while keeping fixed x=1."""
    s = np.r_[np.concatenate([np.linspace(a, b, core.args.subdiv, endpoint=False)
                              for a, b in zip(times[:-1], times[1:])]), times[-1]]
    if core.args.grid_extrema:
        s, path.grid_audit = enrich_grid(path, s)
    if core.args.continuous_limits:
        return plan_continuous(path, s, core.V*core.args.margin, core.A*core.args.margin,
                               core.args.frame_step, fix_start, fix_end, fps, core.args.bisection_u_tol)
    d1, d2, vp, ap = core.constraint_cols(path, bp, s)

    def plan(cap):
        x, _, failures = core.topp(s, d1, d2, vp, ap, cap, fix_start, fix_end)
        jerk_failures = 0
        if core.JMAX is not None:
            xj, jerk_failures = core.jerk_lp(s, d1, d2, vp, ap, cap, fix_start, fix_end, x)
            if xj is not None:
                x = xj
            else:
                jerk_failures = len(s)
        if not np.all(np.isfinite(x)) or np.any(x <= 0):
            raise ValueError('sparse TOPP produced a non-finite or non-positive speed profile')
        return x, failures, jerk_failures

    fast, failures, jerk_failures = plan(core.args.frame_step)
    duration = core.stretch_duration(s, fast)
    intervals = max(1, int(np.ceil(duration * fps - 1e-9)))
    target = intervals / fps
    x = fast
    # Convex combinations preserve the grid's linear inequalities and fixed endpoints.
    # Unlike a global time scale c, this does not change a protected endpoint's sdot=1.
    if target - duration > 1e-11:
        slow = None
        for exponent in range(1, 24):
            trial, nf, nj = plan(core.args.frame_step * .5**exponent)
            if core.stretch_duration(s, trial) >= target:
                slow = trial
                failures = max(failures, nf)
                jerk_failures = max(jerk_failures, nj)
                break
        if slow is None:
            raise ValueError('cannot align sparse segment duration to output FPS with fixed boundary speeds')
        lo, hi = 0., 1.
        for _ in range(70):
            alpha = (lo + hi) / 2
            x = (1-alpha)*fast + alpha*slow
            if core.stretch_duration(s, x) < target:
                lo = alpha
            else:
                hi = alpha
        x = (1-hi)*fast + hi*slow
    u = np.diff(x) / (2*np.diff(s))
    if fix_start and abs(x[0] - 1) > 1e-9 or fix_end and abs(x[-1] - 1) > 1e-9:
        raise ValueError('sparse TOPP failed to preserve a protected endpoint at 1x')
    return s, x, u, intervals, 1., failures, jerk_failures


def retime_episode_sparse(state, action, fps, context, source_time_s=None, plot_path=None, title=''):
    core = SimpleNamespace(**context)
    args = core.args
    count = len(state)
    if not count:
        raise ValueError('cannot retime an empty episode')
    raw_t = np.arange(count, dtype=float)/fps if source_time_s is None else np.asarray(source_time_s, dtype=float)
    if raw_t.shape != (count,) or not np.all(np.isfinite(raw_t)) or np.any(np.diff(raw_t) <= 0):
        raise ValueError('source timestamps must be finite and strictly increasing')
    # Keep the legacy detector on its original frame clock so float32 timestamp
    # rounding cannot move L/R by one frame between the baseline and sparse runs.
    detect_t = np.arange(count, dtype=float)/fps
    if count >= 5:
        reference = core.base_path(detect_t, state[:, :6])
    elif count >= 2:
        reference = CubicSpline(detect_t, state[:, :6])
    else:
        reference = lambda s, nu=0: np.broadcast_to(state[0, :6] if nu == 0 else np.zeros(6), np.shape(s)+(6,))
    # All original samples are used ONLY to detect the same events/protection and dwells.
    events, windows = core.protected_windows(detect_t, state, reference, fps)
    protected_raw = np.zeros(count, dtype=bool)
    for a, b in windows:
        protected_raw[a:b+1] = True
    dwell_kept, dwells = core.find_dwells(state, fps, protected_raw)
    dwell_mask = np.zeros(count, dtype=bool)
    dwell_mask[dwell_kept] = True
    cut_pairs = np.flatnonzero(np.diff(dwell_kept) > 1)
    delta = np.diff(raw_t[dwell_kept])
    delta[cut_pairs] = 1/fps
    td = np.r_[raw_t[0], raw_t[0] + np.cumsum(delta)]
    planning_time = np.full(count, np.nan)
    planning_time[dwell_kept] = td
    cut_ends = np.unique(np.r_[dwell_kept[cut_pairs], dwell_kept[cut_pairs+1]])
    stretches, cursor = [], 0
    for a, b in windows:
        if a > cursor:
            stretches.append(('move', cursor, a))
        stretches.append(('protected', a, b))
        cursor = b
    if cursor < count-1:
        stretches.append(('move', cursor, count-1))
    if not stretches:
        stretches = [('single', 0, 0)]

    fit_mask = protected_raw.copy()
    selected = []
    for kind, a, b in stretches:
        candidates = dwell_kept[(dwell_kept >= a) & (dwell_kept <= b)]
        indices = (select_frames(candidates, raw_t, args.fit_fps, cut_ends[(cut_ends >= a) & (cut_ends <= b)])
                   if kind == 'move' else np.arange(a, b+1))
        fit_mask[indices] = True
        selected.append(indices)

    out, images, source_times, speeds, flags, cuts, accelerations, audits = [], [], [], [], [], [], [], []
    command_base, peak_v, peak_a = [], [], []
    move_seconds = original_move_seconds = planning_move_seconds = 0.
    failures = jerk_failures = 0

    def append(row, image, source_t, speed, protected, in_cut, acc, plan_t, base_action=None):
        out.append(row); images.append(int(image)); source_times.append(float(source_t)); speeds.append(float(speed))
        flags.append(bool(protected)); cuts.append(bool(in_cut)); accelerations.append(acc)
        command_base.append(base_action)

    for segment_id, ((kind, a, b), indices) in enumerate(zip(stretches, selected)):
        if kind != 'move':
            # Adjacent protected windows can touch, but no boundary row is emitted twice.
            for k in indices:
                if source_times and abs(source_times[-1]-raw_t[k]) < 1e-12:
                    continue
                append(state[k].copy(), k, raw_t[k], 1., kind == 'protected', False,
                       reference(detect_t[k], 2), planning_time[k])
            audits.append(dict(kind=kind, original_start=a, original_end=b,
                               input_original_frames=indices.tolist()))
            continue
        ts, q = planning_time[indices], state[indices, :6]
        path = SegmentPath(ts, q, args.smooth_lam, args.blend)
        fix_start, fix_end = bool(protected_raw[a]), bool(protected_raw[b])
        bp = bpa = None
        if core.BASE_ON:
            bp = SegmentPath(ts, state[indices, 7:10], args.base_smooth_lam, args.blend)
            bpa = SegmentPath(ts, action[indices, 7:10], args.base_smooth_lam, args.blend)
        s, x, u, intervals, c, nf, nj = plan_segment(core, path, bp, ts, fix_start, fix_end, fps)
        failures += nf; jerk_failures += nj
        move_seconds += intervals/fps
        original_move_seconds += raw_t[b]-raw_t[a]
        planning_move_seconds += ts[-1]-ts[0]
        ss, sd, sdd, _ = core.sample_stretch(s, x, u, intervals, c, np.arange(intervals+1)/fps)
        ss[0], ss[-1] = ts[0], ts[-1]
        boundary_checks = []
        for side, k, fixed, at in [('start', a, fix_start, ts[0]), ('end', b, fix_end, ts[-1])]:
            if not fixed:
                continue
            fitted_velocity = path(at, 1)
            boundary_checks.append(dict(side=side, original_frame=k, path_speed=1.,
                position_error_deg=np.rad2deg(path(at)-state[k, :6]).tolist(),
                path_velocity_deg_s=np.rad2deg(fitted_velocity).tolist(),
                recorded_velocity_deg_s=np.rad2deg(state[k, 14:20]).tolist(),
                velocity_jump_vs_recorded_deg_s=np.rad2deg(fitted_velocity-state[k, 14:20]).tolist(),
                path_velocity_util=(np.abs(fitted_velocity)/(core.V*args.margin)).tolist()))
        # Fitting stays sparse; images use all original frames surviving dwell removal.
        image_indices = dwell_kept[(dwell_kept >= a) & (dwell_kept <= b)]
        image_times = planning_time[image_indices]
        for m in range(1 if fix_start else 0, intervals if fix_end else intervals+1):
            sv = ss[m]
            k0 = int(np.clip(np.searchsorted(td, sv, side='right')-1, 0, len(td)-2))
            in_cut = dwell_kept[k0+1] - dwell_kept[k0] > 1 and td[k0] < sv < td[k0+1]
            if in_cut:
                qa, qb = state[dwell_kept[k0], :6], state[dwell_kept[k0+1], :6]
                direction = qb-qa
                progress = np.dot(path(sv)-qa, direction)/max(np.dot(direction, direction), 1e-12)
                image = dwell_kept[k0+1 if progress >= .5 else k0]
            else:
                ir = min(int(np.searchsorted(image_times, sv)), len(image_times)-1)
                il = max(ir-1, 0)
                image = image_indices[il if sv-image_times[il] <= image_times[ir]-sv + 1e-12 else ir]
            row = state[image].copy()
            row[:6] = path(sv)
            row[14:20] = path(sv, 1)*sd[m]
            row[7:10] = (bp(sv) if bp is not None else state[image, 7:10])*sd[m]
            ba = None if bpa is None else bpa(np.clip(sv-1/fps, ts[0], ts[-1]))
            append(row, image, np.interp(sv, td, raw_t[dwell_kept]), sd[m], False, in_cut,
                   path(sv, 2)*sd[m]**2 + path(sv, 1)*sdd[m], sv, ba)
        # Report-only dense samples. They never enter fitting, grid construction or TOPP.
        dense_s = (s[:-1, None] + np.diff(s)[:, None]*np.linspace(0, 1, 51)).ravel()
        dense_u = np.repeat(u, 51)
        dense_x = np.repeat(x[:-1], 51) + 2*dense_u*(dense_s-np.repeat(s[:-1], 51))
        dense_v = path(dense_s, 1)*np.sqrt(np.maximum(dense_x, 0))[:, None]
        dense_a = path(dense_s, 2)*dense_x[:, None] + path(dense_s, 1)*dense_u[:, None]
        peak_v.append(np.abs(dense_v).max(0)); peak_a.append(np.abs(dense_a).max(0))
        audits.append(dict(kind='move', original_start=a, original_end=b, segment_id=segment_id,
            input_original_frames=indices.tolist(), input_source_time_s=raw_t[indices].tolist(),
            input_planning_time_s=ts.tolist(), grid_s=s.tolist(), x=x.tolist(), u=u.tolist(),
            path=path.export(), fix_start=fix_start, fix_end=fix_end, output_intervals=intervals,
            duration_s=intervals/fps, c=c, infeasible_grid_points=nf, jerk_dead_ends=nj,
            boundary_velocity_checks=boundary_checks,
            collision_validation='unverified_missing_scene_robot_and_payload_geometry'))
        if args.grid_extrema:
            audits[-1]['grid_extrema'] = path.grid_audit
        if args.continuous_limits:
            audits[-1]['continuous_limits'] = path.continuous_audit

    out, orig = np.asarray(out), np.asarray(images, dtype=np.int64)
    src_t, sdots = np.asarray(source_times), np.asarray(speeds)
    prot, in_cut = np.asarray(flags), np.asarray(cuts)
    if np.any(np.diff(orig) < 0) or np.any(~dwell_mask[orig]):
        raise ValueError('output image mapping entered a removed dwell or moved backwards')
    n = len(out)
    retained = dwell_kept
    # Non-joint action commands follow the original image sequence after dwell removal.
    next_images = np.r_[orig[1:], orig[-1]]
    pred = np.maximum(np.searchsorted(retained, next_images)-1, 0)
    command_frames = np.maximum(retained[pred], orig)
    command_frames[-1] = orig[-1]
    act = action[command_frames].astype(float)
    act[:, 7:10] *= sdots[:, None]
    keep_rec = np.r_[prot[:-1] & prot[1:] & (np.diff(orig) == 1), prot[-1] and orig[-1] == count-1]
    if count == 1:
        keep_rec[:] = True
    next_q = np.vstack([out[1:, :6], out[-1:, :6]])
    act[~keep_rec, :6] = next_q[~keep_rec]
    # Every protected state/image is raw. Preserve raw action for consecutive protected pairs.
    act[keep_rec] = action[orig[keep_rec]]
    if core.BASE_ON:
        for i in np.flatnonzero(~keep_rec):
            j = min(i+1, n-1)
            if command_base[j] is not None:
                act[i, 7:10] = command_base[j]*sdots[i]
    alignment = np.rad2deg(np.abs(out[:, :6]-state[orig, :6]))
    boundary_jumps = [abs(v) for a in audits for c in a.get('boundary_velocity_checks', [])
                      for v in c['velocity_jump_vs_recorded_deg_s']]
    report = dict(src_frames=count, frames=n, src_seconds=count/fps, seconds=n/fps,
        speedup=(count-1)/max(n-1, 1), events=len(events), windows=len(windows),
        protected_rows=int(prot.sum()), infeasible_grid_points=failures, fit_fps=float(args.fit_fps),
        fit_input_frames=int(fit_mask.sum()), dwell_kept_frames=len(dwell_kept),
        image_matching='nearest_original_frame_after_dwell_removal', image_source_fps=float(fps),
        dwell_cuts=len(dwells), dwell_removed_frames=count-len(dwell_kept),
        dwell_removed_seconds=(count-len(dwell_kept))/fps,
        motion_original_seconds=float(original_move_seconds), motion_planning_seconds=float(planning_move_seconds),
        motion_output_seconds=float(move_seconds),
        retimed_peak_v_util=(np.max(peak_v, axis=0)/core.V).tolist() if peak_v else [0.]*6,
        retimed_peak_a_util=(np.max(peak_a, axis=0)/core.A).tolist() if peak_a else [0.]*6,
        output_fd_peak_v_util=(np.abs(np.diff(out[:, :6], axis=0)).max(0)*fps/core.V).tolist() if n>1 else [0.]*6,
        image_offset_max_s=float(np.abs(src_t-raw_t[orig])[~in_cut].max(initial=0)),
        cut_rows=int(in_cut.sum()), cut_state_vs_image_max_deg=float(alignment[in_cut].max(initial=0)),
        image_pose_max_error_deg=alignment.max(0).tolist(),
        image_pose_p95_error_deg=np.quantile(alignment, .95, axis=0).tolist(),
        boundary_velocity_jump_max_deg_s=max(boundary_jumps, default=0.),
        endpoint_error_rad=float(np.max(np.abs(out[-1, :6]-state[-1, :6]))),
        collision_validation='unverified: no reliable scene, robot collision meshes or carried-box geometry',
        **core.extra_limits_report(out, act, fps, jerk_failures, prot))
    report['dense_effective_limits_passed'] = bool(
        failures == 0 and jerk_failures == 0
        and max(report['retimed_peak_v_util']) <= args.margin + 1e-6
        and max(report['retimed_peak_a_util']) <= args.margin + 1e-6)
    report['dense_check_samples_per_grid_interval'] = 51
    report['boundary_velocity_continuity_matched'] = bool(max(boundary_jumps, default=0.) <= 1e-6)
    if args.continuous_limits:
        report['continuous_limits'] = dict(enabled=True, ordinary_segments_passed=True,
            segments=[s['continuous_limits'] for s in audits if 'continuous_limits' in s],
            note='Continuous checks cover ordinary segments including their endpoint sides; raw protected motion and joins need separate validation.')
    if plot_path:
        core.plot_episode(plot_path, title, np.arange(n)/fps, sdots, out[:, 14:20], np.asarray(accelerations),
                          prot, count/fps, (), *core.extra_limits_series(out, fps))
    return dict(state=out.astype(np.float32), action=act.astype(np.float32), orig_frame=orig,
        src_t=src_t, sdot=sdots, protected=prot, in_cut=in_cut, report=report,
        sampling_map=dict(original_frame_index=np.arange(count), original_time_s=raw_t,
                          dwell_kept=dwell_mask, fit_kept=fit_mask, protected=protected_raw,
                          planning_time_s=planning_time),
        fit_audit=dict(fit_fps=args.fit_fps, source_fps=fps, subdiv=args.subdiv,
                       image_matching='nearest_original_frame_after_dwell_removal',
                       protected_windows=[list(w) for w in windows], dwell_windows=[list(w) for w in dwells],
                       segments=audits))
