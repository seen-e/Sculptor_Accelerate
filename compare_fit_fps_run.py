"""Independent dense verification and human-readable baseline vs sparse-FPS report."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import runpy
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from scipy.interpolate import PPoly


def dense_peaks(path, s, x, u, c=1., subdivisions=200):
    # Independent of output frames and TOPP grid evaluation. Include BOTH sides
    # of each acceleration discontinuity rather than interpolating acceleration.
    s, x, u = map(np.asarray, (s, x, u))
    fractions = np.linspace(0, 1, subdivisions+1)
    points = (s[:-1, None]+np.diff(s)[:, None]*fractions).ravel()
    acceleration = np.repeat(u, len(fractions))
    speed_squared = np.repeat(x[:-1], len(fractions)) + 2*acceleration*(points-np.repeat(s[:-1], len(fractions)))
    d1, d2 = path(points, 1), path(points, 2)
    v = np.abs(d1*np.sqrt(np.maximum(speed_squared, 0))[:, None]/c)
    a = np.abs((d2*speed_squared[:, None]+d1*acceleration[:, None])/c**2)
    return v.max(0), a.max(0)


def exported_path(spec):
    polys = [PPoly(np.asarray(p['c']), np.asarray(p['x'])) for p in spec['polynomials']]
    # Quintic correction is evaluated independently using polynomial derivatives.
    weight = np.polynomial.Polynomial([1, 0, 0, -10, 15, -6])

    def evaluate(t, order=0):
        t = np.asarray(t)
        result = np.stack([p(t, order) for p in polys], axis=-1)
        for edge, sign, error in zip([spec['times'][0], spec['times'][-1]], [1, -1], spec['endpoint_corrections_rad']):
            r = (t-edge)*sign/spec['blend_s']
            w = np.where((r >= 0) & (r < 1), weight.deriv(order)(r)*(sign/spec['blend_s'])**order, 0.)
            result += w[..., None]*np.asarray(error)
        return result
    return evaluate


def selected_checks(raw, result, mapping, sample_map, audit):
    q = np.stack(raw['observation.state'])
    times = raw.timestamp.to_numpy()
    out = np.stack(result['observation.state'])
    prot = mapping.protected.to_numpy()
    images = mapping.original_frame_index.to_numpy()
    wanted = np.zeros(len(raw), dtype=bool)
    for left, right in audit['protected_windows']:
        wanted[left:right+1] = True
        for boundary in [left, right]:
            assert np.count_nonzero(np.isclose(mapping.source_time_s, times[boundary], atol=1e-10, rtol=0)) == 1
    np.testing.assert_array_equal(images[prot], np.flatnonzero(wanted))
    np.testing.assert_array_equal(out[prot], q[images[prot]])
    np.testing.assert_array_equal(mapping.path_speed[prot], np.ones(prot.sum()))
    assert sample_map.dwell_kept.to_numpy()[images].all()
    assert np.all(np.diff(mapping.source_time_s) > 0)
    grids = []
    for segment in audit['segments']:
        if segment['kind'] != 'move':
            continue
        frames = np.asarray(segment['input_original_frames'])
        candidates = np.flatnonzero(sample_map.dwell_kept.to_numpy())
        candidates = candidates[(candidates >= segment['original_start']) & (candidates <= segment['original_end'])]
        ordinary = (~prot) & (~mapping.in_cut.to_numpy()) & (mapping.source_time_s.to_numpy() >= times[frames[0]]) & (mapping.source_time_s.to_numpy() <= times[frames[-1]])
        expected_images = [candidates[np.flatnonzero(abs(times[candidates]-t) <= min(abs(times[candidates]-t))+1e-12)[0]]
                           for t in mapping.source_time_s.to_numpy()[ordinary]]
        np.testing.assert_array_equal(images[ordinary], expected_images)
        ts = np.asarray(segment['input_planning_time_s'])
        np.testing.assert_array_equal(segment['input_source_time_s'], times[frames])
        np.testing.assert_array_equal(segment['path']['q_rad'], q[frames, :6])
        assert frames[0] == segment['original_start'] and frames[-1] == segment['original_end']
        expected_grid = np.r_[np.concatenate([np.linspace(a, b, audit['subdiv'], endpoint=False)
                                               for a, b in zip(ts[:-1], ts[1:])]), ts[-1]]
        if 'grid_extrema' in segment:
            np.testing.assert_array_equal(np.sort(np.r_[expected_grid, segment['grid_extrema']['added_s']]), segment['grid_s'])
        else:
            np.testing.assert_array_equal(expected_grid, segment['grid_s'])
        path = exported_path(segment['path'])
        np.testing.assert_allclose(path(ts[[0, -1]]), q[frames[[0, -1]], :6], atol=1e-12)
        if segment['fix_start']:
            assert abs(segment['x'][0]-1) < 1e-9
        if segment['fix_end']:
            assert abs(segment['x'][-1]-1) < 1e-9
        if not audit['dwell_windows']:
            # Independent nearest-real-frame implementation, including local phase.
            candidates = np.arange(frames[0], frames[-1]+1)
            start, end = times[frames[[0, -1]]]
            targets = start + np.arange(int(np.floor((end-start)*audit['fit_fps']))+1)/audit['fit_fps']
            nearest = [candidates[np.flatnonzero(np.abs(times[candidates]-t) <= np.min(np.abs(times[candidates]-t))+1e-12)[0]]
                       for t in targets]
            expected = np.unique(np.r_[nearest, frames[0], frames[-1]])
            np.testing.assert_array_equal(frames, expected)
        grids.append(dict(input_points=len(frames), grid_points=len(expected_grid)))
    return dict(protected_boundaries_complete=True, protected_states_bitwise_original=True,
                no_duplicate_boundary_output_rows=True, fitting_uses_selected_angles=True,
                exact_subdiv_per_retained_pair=True, image_indices_exclude_removed_dwells=True,
                images_nearest_original_fps=True,
                grids=grids)


def video_path(root, info, e, camera):
    return root/info['video_path'].format(video_key=camera, chunk_index=int(e[f'videos/{camera}/chunk_index']),
                                         file_index=int(e[f'videos/{camera}/file_index']))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--episodes', type=int, nargs='+', default=[0, 9, 22, 23])
    parser.add_argument('--previous-fit', type=Path, help='Previous sparse run with images restricted to fitting samples')
    args = parser.parse_args()
    root, source = args.run, args.source
    baseline = next((root/'baseline').glob('*_retime'))
    sparse = next((root/'fit5').glob('*_retime'))
    output = root/'comparison'
    output.mkdir(exist_ok=True)
    info = json.loads((source/'meta/info.json').read_text())
    fps = float(info['fps'])
    raw_data = pq.read_table(source/'data').to_pandas()
    baseline_data = pq.read_table(baseline/'data').to_pandas()
    sparse_data = pq.read_table(sparse/'data').to_pandas()
    bm = pq.read_table(baseline/'frame_map.parquet').to_pandas()
    sm = pq.read_table(sparse/'frame_map.parquet').to_pandas()
    sampling = pq.read_table(sparse/'sampling_map.parquet').to_pandas()
    br = json.loads((baseline/'retime_report.json').read_text())
    sr = json.loads((sparse/'retime_report.json').read_text())
    image_comparison, image_rows = [], []
    if args.previous_fit:
        previous_data = pq.read_table(args.previous_fit/'data').to_pandas()
        previous_map = pq.read_table(args.previous_fit/'frame_map.parquet').to_pandas()
        for ep in sorted(raw_data.episode_index.unique()):
            old = previous_data[previous_data.episode_index == ep].sort_values('frame_index')
            new = sparse_data[sparse_data.episode_index == ep].sort_values('frame_index')
            om = previous_map[previous_map.episode_index == ep].sort_values('frame_index')
            nm = sm[sm.episode_index == ep].sort_values('frame_index')
            oq, nq = np.stack(old['observation.state']), np.stack(new['observation.state'])
            np.testing.assert_array_equal(oq[:, :6], nq[:, :6])
            np.testing.assert_array_equal(oq[:, 14:20], nq[:, 14:20])
            for key in ['source_time_s', 'path_speed', 'protected', 'in_cut']:
                np.testing.assert_array_equal(om[key], nm[key])
            old_plan = json.loads((args.previous_fit/f'fit_plans/ep{ep:03d}.json').read_text())
            new_plan = json.loads((sparse/f'fit_plans/ep{ep:03d}.json').read_text())
            assert old_plan['segments'] == new_plan['segments']
            raw = raw_data[raw_data.episode_index == ep].sort_values('frame_index')
            raw_q = np.stack(raw['observation.state']).astype(float)
            values = []
            for q, mapping in [(oq, om), (nq, nm)]:
                values.append(float(np.rad2deg(abs(q[:, :6].astype(float)-raw_q[mapping.original_frame_index, :6])).max()))
            image_comparison.append(dict(episode=int(ep), sparse_image_max_deg=values[0],
                                         original_image_max_deg=values[1], trajectory_bitwise_unchanged=True))
            if ep in args.episodes:
                image_rows.append(f'<tr><td>{ep}</td><td>{values[0]:.3f}°</td><td>{values[1]:.3f}°</td></tr>')
    old_argv = sys.argv
    sys.argv = ['retime_lerobot.py', '--no-config', '--src', 'unused']
    m = runpy.run_path(str(Path(__file__).with_name('retime_lerobot.py')), run_name='dense_baseline_check')
    sys.argv = old_argv
    fn = m['retime_episode']
    baseline_planner = fn.__globals__['retime_stretch']
    results, rows_html = [], []
    all_boundaries = []
    # Structural acceptance is checked for ALL exported episodes, independently of the detailed selection.
    for ep in sorted(raw_data.episode_index.unique()):
        raw = raw_data[raw_data.episode_index == ep].sort_values('frame_index')
        out = sparse_data[sparse_data.episode_index == ep].sort_values('frame_index')
        fm = sm[sm.episode_index == ep].sort_values('frame_index')
        sample = sampling[sampling.episode_index == ep].sort_values('original_frame_index')
        audit = json.loads((sparse/f'fit_plans/ep{ep:03d}.json').read_text())
        checks = selected_checks(raw, out, fm, sample, audit)
        all_boundaries.append(dict(episode=int(ep), **checks))
    for ep in args.episodes:
        raw = raw_data[raw_data.episode_index == ep].sort_values('frame_index')
        original_q = np.stack(raw['observation.state']).astype(float)
        original_a = np.stack(raw['action']).astype(float)
        base_out = baseline_data[baseline_data.episode_index == ep].sort_values('frame_index')
        fit_out = sparse_data[sparse_data.episode_index == ep].sort_values('frame_index')
        base_map = bm[bm.episode_index == ep].sort_values('frame_index')
        fit_map = sm[sm.episode_index == ep].sort_values('frame_index')
        audit = json.loads((sparse/f'fit_plans/ep{ep:03d}.json').read_text())
        base_peaks, base_duration, base_join = [], [], []

        def capture(path, bp, ts, fa, fb, fixed_start, fixed_end, out_fps):
            planned = baseline_planner(path, bp, ts, fa, fb, fixed_start, fixed_end, out_fps)
            s, x, u, intervals, c, _, _ = planned
            base_peaks.append(dense_peaks(path, s, x, u, c))
            base_duration.append(intervals/out_fps)
            for k, fixed in [(fa, fixed_start), (fb, fixed_end)]:
                if fixed:
                    base_join.append(np.abs(np.rad2deg(path(ts[k], 1)/c-original_q[k, 14:20])).max())
            return planned

        fn.__globals__['retime_stretch'] = capture
        rerun = fn(original_q, original_a, fps)
        fn.__globals__['retime_stretch'] = baseline_planner
        np.testing.assert_array_equal(rerun['state'], np.stack(base_out['observation.state']))
        np.testing.assert_array_equal(rerun['action'], np.stack(base_out['action']))
        np.testing.assert_array_equal(rerun['orig_frame'], base_map.original_frame_index)
        np.testing.assert_array_equal(base_map.original_frame_index[base_map.protected],
                                      fit_map.original_frame_index[fit_map.protected])
        sparse_peaks = [dense_peaks(exported_path(s['path']), s['grid_s'], s['x'], s['u'])
                        for s in audit['segments'] if s['kind'] == 'move']
        summaries = {}
        for name, out, mapping, peaks, duration in [
                ('baseline', base_out, base_map, base_peaks, sum(base_duration)),
                ('fit5', fit_out, fit_map, sparse_peaks,
                 sum(s['duration_s'] for s in audit['segments'] if s['kind'] == 'move'))]:
            state = np.stack(out['observation.state'])
            error = np.rad2deg(np.abs(state[:, :6]-original_q[mapping.original_frame_index, :6]))
            v = np.max([p[0] for p in peaks], axis=0)
            a = np.max([p[1] for p in peaks], axis=0)
            accel_ratio = a/m['A']
            summaries[name] = dict(frames=len(out), total_seconds=len(out)/fps, motion_seconds=duration,
                velocity_peak_deg_s=np.rad2deg(v).tolist(), acceleration_peak_deg_s2=np.rad2deg(a).tolist(),
                velocity_util=(v/m['V']).tolist(), acceleration_util=accel_ratio.tolist(),
                effective_velocity_util=(v/(m['V']*m['args'].margin)).tolist(),
                effective_acceleration_util=(a/(m['A']*m['args'].margin)).tolist(),
                image_pose_max_error_deg=error.max(0).tolist(),
                image_pose_p95_error_deg=np.quantile(error, .95, axis=0).tolist(),
                image_time_error_max_s=float(np.max(np.abs(mapping.source_time_s-raw.timestamp.to_numpy()[mapping.original_frame_index]))),
                physical_limits_passed=bool(max(v/m['V']) <= 1.0001 and max(accel_ratio) <= 1.0001),
                effective_limits_passed=bool(max(v/m['V']) <= m['args'].margin+1e-4 and max(accel_ratio) <= m['args'].margin+1e-4))
        summaries['baseline']['boundary_velocity_jump_max_deg_s'] = float(max(base_join, default=0))
        summaries['fit5']['boundary_velocity_jump_max_deg_s'] = float(max(
            [abs(v) for s in audit['segments'] for b in s.get('boundary_velocity_checks', [])
             for v in b['velocity_jump_vs_recorded_deg_s']], default=0))
        detail = dict(episode=ep, **summaries,
                      motion_gain_percent=100*(1-summaries['fit5']['motion_seconds']/summaries['baseline']['motion_seconds']),
                      retained_input_frames=int(sampling[sampling.episode_index == ep].fit_kept.sum()),
                      collision_validation='未验证：没有可靠场景、整臂碰撞模型及货箱几何。所有普通段，包括可能的窄间隙，均未获得碰撞验证。')
        results.append(detail)
        np.savez_compressed(output/f'ep{ep:03d}_comparison.npz', original_time_s=raw.timestamp.to_numpy(),
                            original_q_rad=original_q[:, :6], baseline_source_time_s=base_map.source_time_s.to_numpy(),
                            baseline_q_rad=np.stack(base_out['observation.state'])[:, :6],
                            fit5_source_time_s=fit_map.source_time_s.to_numpy(),
                            fit5_q_rad=np.stack(fit_out['observation.state'])[:, :6])
        fig, axes = plt.subplots(2, 2, figsize=(13, 7))
        axes[0, 0].plot(raw.timestamp, np.rad2deg(original_q[:, 3]), color='.6', label='Original J4', linewidth=1)
        axes[0, 0].plot(base_map.source_time_s, np.rad2deg(np.stack(base_out['observation.state'])[:, 3]), label='Baseline', linewidth=1)
        axes[0, 0].plot(fit_map.source_time_s, np.rad2deg(np.stack(fit_out['observation.state'])[:, 3]), label='Fit 5 FPS', linewidth=1, linestyle='--')
        axes[0, 0].set(xlabel='Original time (s)', ylabel='J4 angle (deg)')
        for ax, key, label in [(axes[0, 1], 'image_pose_max_error_deg', 'Max state vs image pose error (deg)'),
                               (axes[1, 0], 'velocity_util', 'Dense speed / physical limit'),
                               (axes[1, 1], 'acceleration_util', 'Dense acceleration / physical limit')]:
            for name, shift, color in [('baseline', -.18, 'tab:blue'), ('fit5', .18, 'tab:orange')]:
                ax.bar(np.arange(6)+shift, summaries[name][key], .34, label=name, color=color)
            ax.set(xticks=np.arange(6), xticklabels=[f'J{i}' for i in range(1, 7)], ylabel=label)
            if 'util' in key:
                ax.axhline(1, color='red', linestyle='--', linewidth=1)
                ax.axhline(m['args'].margin, color='.4', linestyle=':', linewidth=1)
        for ax in axes.flat:
            ax.legend(fontsize=8)
            ax.grid(alpha=.15)
        fig.suptitle(f'Episode {ep}: baseline vs 5 FPS fitting input (output stays 30 FPS)')
        fig.tight_layout()
        fig.savefig(output/f'ep{ep:03d}.png', dpi=130)
        plt.close(fig)
        b, f = summaries['baseline'], summaries['fit5']
        rows_html.append(f'<tr><td>{ep}</td><td>{b["total_seconds"]:.3f} → {f["total_seconds"]:.3f}</td>'
                         f'<td>{b["motion_seconds"]:.3f} → {f["motion_seconds"]:.3f}</td>'
                         f'<td>{detail["motion_gain_percent"]:.2f}%</td>'
                         f'<td>{max(b["acceleration_util"]):.4f} → {max(f["acceleration_util"]):.4f}</td>'
                         f'<td>{max(b["image_pose_max_error_deg"]):.3f}° → {max(f["image_pose_max_error_deg"]):.3f}°</td>'
                         f'<td>{f["boundary_velocity_jump_max_deg_s"]:.3f}°/s</td></tr>')
        print(json.dumps(detail, ensure_ascii=False), flush=True)

    # Verify all 340 encoded streams: same output FPS, frame count and dimensions.
    video_checks = 0
    for dataset in [baseline, sparse]:
        episodes = pq.read_table(dataset/'meta/episodes').to_pandas()
        for _, e in episodes.iterrows():
            for camera, spec in info['features'].items():
                if spec['dtype'] != 'video':
                    continue
                video = video_path(dataset, info, e, camera)
                stream = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                    '-show_entries', 'stream=nb_read_frames,avg_frame_rate,width,height', '-of', 'json', str(video)]))['streams'][0]
                numerator, denominator = map(float, stream['avg_frame_rate'].split('/'))
                assert numerator/denominator == fps
                assert int(stream['nb_read_frames']) == int(e['length'])
                assert [stream['height'], stream['width']] == spec['shape'][:2]
                video_checks += 1

    # Actual encoded input-frame selection comparison, equal wall-clock playback.
    ep = 22 if 22 in args.episodes else args.episodes[0]
    camera = 'observation.images.surround'
    inputs, durations = [], []
    for dataset in [baseline, sparse]:
        eps = pq.read_table(dataset/'meta/episodes').to_pandas()
        e = eps[eps.episode_index == ep].iloc[0]
        inputs += ['-i', str(video_path(dataset, info, e, camera))]
        durations.append(int(e['length'])/fps)
    max_duration = max(durations)
    filters = []
    for i, name in enumerate(['Baseline fit=-1', 'Sparse fit=5']):
        filters.append(f'[{i}:v]setpts=PTS-STARTPTS,scale=480:480,pad=480:530:0:50:color=0x152132,'
                       f"drawtext=text='{name}   {durations[i]:.3f}s':x=15:y=15:fontsize=22:fontcolor=white,"
                       f'tpad=stop_mode=clone:stop_duration={max_duration-durations[i]}[v{i}]')
    filters.append('[v0][v1]hstack=inputs=2[v]')
    (output/'video_filter.txt').write_text(';\n'.join(filters))
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-filter_complex_threads', '1', *inputs,
                    '-filter_complex_script', str(output/'video_filter.txt'), '-map', '[v]', '-t', str(max_duration),
                    '-r', str(fps), '-c:v', 'libx264', '-threads', '2', '-crf', '20', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', str(output/f'ep{ep:03d}_baseline_vs_fit5.mp4')], check=True)
    total = dict(baseline_seconds=br['seconds'], fit5_seconds=sr['seconds'],
                 saved_seconds=br['seconds']-sr['seconds'], percent=100*(1-sr['seconds']/br['seconds']))
    manifest = dict(source=str(source), baseline=str(baseline), fit5=str(sparse), output_fps=fps,
                    independent_dense_subdivisions_per_grid_interval=200,
                    verification_only_no_optimizer_feedback=True, effective_margin=m['args'].margin,
                    total=total, all_episode_structural_checks=all_boundaries,
                    image_matching_comparison=image_comparison,
                    video_streams_verified=video_checks, episodes=results,
                    source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in [Path(__file__), Path(__file__).with_name('retime_lerobot.py'),
                                             Path(__file__).with_name('retime_sparse.py')]})
    (output/'comparison.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    (output/'baseline_report.json').write_text(json.dumps(br, indent=2))
    (output/'fit5_report.json').write_text(json.dumps(sr, indent=2))
    figures = ''.join(f'<h2>Episode {ep}</h2><img src="ep{ep:03d}.png" alt="Episode {ep} 关节角、密采样限值和图像姿态误差">' for ep in args.episodes)
    image_section = ('<h2>仅改变图片匹配来源：5 FPS → 原始 30 FPS</h2>'
                     '<p>全部 episode 的输出关节角、关节速度、时间映射、拟合曲线及求解网格均与修改前完全一致。</p>'
                     '<table><tr><th>Episode</th><th>修改前最大图像姿态差</th><th>修改后最大图像姿态差</th></tr>'
                     + ''.join(image_rows) + '</table>') if image_rows else ''
    document = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>fit-fps=5 与原始 FPS 基线对比</title><style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1160px;margin:30px auto;padding:0 20px;color:#203047}}h1,h2{{color:#14253a}}table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}img,video{{width:100%;height:auto}}.scroll{{overflow-x:auto}}.notice{{border-left:4px solid #c47500;padding:12px 18px;background:#fff6e5}}</style>
<h1>低 FPS 输入实验：5 FPS 对比原流程</h1>
<p>34 条 episode 均运行两种配置，输出仍为 30 FPS。普通段六轴按 5 FPS 抽样拟合，图像独立从原始 30 FPS 帧中就近匹配；保护段逐帧保留。相同限值、margin=0.98、frame-step=3、subdiv=4。</p>
{image_section}
<p>总播放时长：<b>{total['baseline_seconds']:.3f} → {total['fit5_seconds']:.3f} s</b>，减少 {total['saved_seconds']:.3f} s（{total['percent']:.2f}%）。下表单独统计普通搬运段耗时，避免保护区掩盖收益。</p>
<p class="notice"><b>结果更快，但尚未通过完整验收。</b>保护边界与采样规则通过；独立密采样发现网格间加速度超限。图像按原始帧率匹配后仍有姿态偏差，且存在接头速度差。不能把时长减少解读为已验证可执行的收益。</p>
<div class="scroll"><table><tr><th>Episode</th><th>总时长：基线→5 FPS (s)</th><th>搬运时长：基线→5 FPS (s)</th><th>搬运耗时减少</th><th>最大加速度/物理上限：基线→5 FPS</th><th>最大图像姿态差：基线→5 FPS</th><th>5 FPS 接头速度差</th></tr>{''.join(rows_html)}</table></div>
<p>比值 1 是参数给定的物理上限；实际求解限值为其 0.98 倍。密采样每个求解小区间再取 200 份，仅用于验证，不参与拟合或 TOPP。保护段原始运动不包含在普通段的解析峰值统计中。接头速度差是拟合端点速度与保护边界记录速度之差；倍率为 1 并不保证两者相等。</p>
<p>34 条轨迹的 L/R、保护区逐帧保留、无重复边界、拟合输入、细分节点和图像索引检查均通过。{video_checks} 个视频流已检查帧数、分辨率与输出 FPS。普通段图像从原始 30 FPS 帧中就近匹配，可重复使用；规则时间轴上取帧时间差最多约 16.7 ms（悬停剪除跳跃除外），图像对齐是否可接受仍需业务阈值。</p>
<p class="notice"><b>碰撞情况未验证：</b>当前没有可靠场景、整臂碰撞网格和货箱几何；所有普通段（含可能的窄间隙）均未检查整臂与货箱的扫掠碰撞。</p>
<h2>Episode {ep} 实际导出视频</h2><p>两侧以相同播放时钟运行；先结束的一侧停留在最后一帧。</p><video controls preload="metadata" src="ep{ep:03d}_baseline_vs_fit5.mp4"></video>
{figures}<p>复核数据：<a href="comparison.json">完整比较 JSON</a> · <a href="baseline_report.json">基线运行报告</a> · <a href="fit5_report.json">5 FPS 运行报告</a></p></html>'''
    (output/'report.html').write_text(document, encoding='utf-8')
    print(json.dumps(dict(total=total, structural_episodes=len(all_boundaries), verified_video_streams=video_checks)), flush=True)


if __name__ == '__main__':
    main()
