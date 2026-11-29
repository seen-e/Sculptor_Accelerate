"""Independent all-episode validation of angle-extremum grid enrichment."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


def read_episode(table, ep):
    return table[table.episode_index == ep].sort_values('frame_index')


def check_segments(segments, vmax, amax, margin):
    # Fresh analytic evaluation at 201 locations in EVERY solver interval;
    # retain both sides of discontinuous acceleration at shared nodes.
    peak_v, peak_a = np.zeros(6), np.zeros(6)
    node_peak = boundary_peak = interior_peak = 0.
    missed_intervals = 0
    worst = None
    for seg in segments:
        s, x, u = (np.asarray(seg[k]) for k in ['s', 'x', 'u'])
        f = np.linspace(0, 1, 201)
        tt = s[:-1, None] + np.diff(s)[:, None]*f
        xx = x[:-1, None] + 2*u[:, None]*(tt-s[:-1, None])
        path, c = seg['path'], seg['c']
        d1, d2 = path(tt, 1), path(tt, 2)
        vel = abs(d1*np.sqrt(np.maximum(xx, 0))[..., None])/c
        acc = abs(d2*xx[..., None]+d1*u[:, None, None])/c**2
        vr, ar = vel/vmax, acc/amax
        peak_v = np.maximum(peak_v, vr.max(axis=(0, 1)))
        peak_a = np.maximum(peak_a, ar.max(axis=(0, 1)))
        ends = ar[:, [0, -1], :]
        node_peak = max(node_peak, float(ends.max()))
        interior_peak = max(interior_peak, float(ar[:, 1:-1, :].max()))
        if seg['fixed_start']:
            boundary_peak = max(boundary_peak, float(ar[0, 0].max()))
        if seg['fixed_end']:
            boundary_peak = max(boundary_peak, float(ar[-1, -1].max()))
        missed = (ends.max(axis=1) <= margin+1e-6) & (ar[:, 1:-1, :].max(axis=1) > margin+1e-6)
        missed_intervals += int(np.any(missed, axis=1).sum())
        k, h, j = np.unravel_index(np.argmax(ar), ar.shape)
        if worst is None or ar[k, h, j] > worst['ratio']:
            worst = dict(ratio=float(ar[k, h, j]), joint=int(j+1), s=float(tt[k, h]),
                         acceleration_deg_s2=float(np.rad2deg(acc[k, h, j])),
                         limit_deg_s2=float(np.rad2deg(amax[j])), interval=[float(s[k]), float(s[k+1])],
                         interval_endpoint_ratio=ends[k, :, j].tolist(),
                         on_solver_node=bool(h in (0, len(f)-1)),
                         on_protected_boundary=bool((k == 0 and h == 0 and seg['fixed_start']) or
                                                    (k == len(u)-1 and h == len(f)-1 and seg['fixed_end'])),
                         segment_fallback_count=int(seg['failures']))
    return dict(velocity_ratio=peak_v.tolist(), acceleration_ratio=peak_a.tolist(),
                max_node_acceleration_ratio=node_peak, max_boundary_acceleration_ratio=boundary_peak,
                max_interior_acceleration_ratio=interior_peak,
                intervals_with_margin_passed_endpoints_but_failed_interior=missed_intervals,
                physical_acceleration_passed=bool(max(peak_a) <= 1+1e-6),
                margin_acceleration_passed=bool(max(peak_a) <= margin+1e-6), worst=worst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True)
    args = p.parse_args()
    output = args.run/'comparison'
    output.mkdir(exist_ok=True)
    modified = next((args.run/'extrema').glob('*_retime'))
    original = pq.read_table(args.source/'data').to_pandas()
    datasets = dict(baseline=args.baseline, extrema=modified)
    data = {k: pq.read_table(v/'data').to_pandas() for k, v in datasets.items()}
    maps = {k: pq.read_table(v/'frame_map.parquet').to_pandas() for k, v in datasets.items()}
    reports = {k: json.loads((v/'retime_report.json').read_text()) for k, v in datasets.items()}
    modules = {}
    for name in datasets:
        sys.argv = ['retime_lerobot.py', '--no-config', '--src', 'unused'] + (['--grid-extrema'] if name == 'extrema' else [])
        modules[name] = runpy.run_path(str(Path(__file__).with_name('retime_lerobot.py')), run_name='grid_check_'+name)
    results = []
    for ep in sorted(original.episode_index.unique()):
        raw = read_episode(original, ep)
        q, a = np.stack(raw['observation.state']).astype(float), np.stack(raw['action']).astype(float)
        captured = {}
        detail = dict(episode=int(ep))
        for name, module in modules.items():
            fn = module['retime_episode']
            planner = fn.__globals__['retime_stretch']
            segments = []
            def capture(path, bp, ts, fa, fb, fixed_start, fixed_end, fps):
                planned = planner(path, bp, ts, fa, fb, fixed_start, fixed_end, fps)
                s, x, u, n, c, failures, _ = planned
                segments.append(dict(path=path, s=s, x=x, u=u, c=c, failures=failures,
                                     fixed_start=fixed_start, fixed_end=fixed_end, duration=n/fps,
                                     audit=getattr(path, 'grid_audit', None)))
                return planned
            fn.__globals__['retime_stretch'] = capture
            start = time.perf_counter()
            rerun = fn(q, a, 30.)
            elapsed = time.perf_counter()-start
            fn.__globals__['retime_stretch'] = planner
            saved = read_episode(data[name], ep)
            fm = read_episode(maps[name], ep)
            np.testing.assert_array_equal(rerun['state'], np.stack(saved['observation.state']))
            np.testing.assert_array_equal(rerun['action'], np.stack(saved['action']))
            np.testing.assert_array_equal(rerun['orig_frame'], fm.original_frame_index)
            np.testing.assert_array_equal(rerun['src_t'], fm.source_time_s)
            protected = fm.protected.to_numpy()
            np.testing.assert_array_equal(np.stack(saved['observation.state'])[protected], q[fm.original_frame_index.to_numpy()[protected]].astype(np.float32))
            detail[name] = dict(**check_segments(segments, module['V'], module['A'], module['args'].margin),
                                frames=len(saved), total_seconds=len(saved)/30., motion_seconds=sum(s['duration'] for s in segments),
                                solver_seconds=elapsed, grid_points=sum(len(s['s']) for s in segments),
                                fallbacks=rerun['report']['infeasible_grid_points'],
                                added_points=sum(s['audit']['added_points'] for s in segments if s['audit']),
                                min_grid_step_s=min(float(np.diff(s['s']).min()) for s in segments))
            captured[name] = segments
        base_segs, new_segs = captured['baseline'], captured['extrema']
        assert len(base_segs) == len(new_segs)
        for old, new in zip(base_segs, new_segs):
            assert old['s'][0] == new['s'][0] and old['s'][-1] == new['s'][-1]
            assert np.isin(old['s'], new['s']).all()
            t = np.unique(np.r_[old['s'], new['s'], (old['s'][:-1]+old['s'][1:])/2])
            for nu in range(3):
                np.testing.assert_array_equal(old['path'](t, nu), new['path'](t, nu))
            for point in new['audit']['angle_extrema']:
                assert min(abs(new['s']-point['s'])) <= 1e-9
                assert abs(new['path'](point['s'], 1)[point['joint']-1]) < 1e-7
            # Independent sign-bracket root check; roots themselves were found algebraically.
            from scipy.optimize import brentq
            scan = np.linspace(new['s'][0], new['s'][-1], max(1001, 20*len(old['s'])))
            slopes = new['path'](scan, 1)
            for j in range(6):
                for k in np.flatnonzero(slopes[:-1, j]*slopes[1:, j] < 0):
                    root = brentq(lambda z: new['path'](z, 1)[j], scan[k], scan[k+1], xtol=1e-13)
                    # Ignore only intervals numerically indistinguishable from a flat path.
                    if max(abs(slopes[k:k+2, j])) > 1e-10:
                        assert min(abs(new['s']-root)) < 1e-8
        for name in datasets:
            fm = read_episode(maps[name], ep)
            prot = fm[fm.protected].original_frame_index.to_numpy()
            if name == 'baseline': original_prot = prot
            else: np.testing.assert_array_equal(prot, original_prot)
        detail['same_fitted_path_and_protection'] = True
        detail['old_grid_preserved_and_extrema_included'] = True
        results.append(detail)
        # Reusable snapshots for visual review and dense arrays for selected episodes.
        if ep in [0, 1, 9, 22, 23, 33]:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
            for name, shift, color in [('baseline', -.18, '#2477b3'), ('extrema', .18, '#db8620')]:
                axes[0].bar(np.arange(6)+shift, detail[name]['acceleration_ratio'], .34, color=color, label=name)
                axes[1].bar(np.arange(6)+shift, detail[name]['velocity_ratio'], .34, color=color, label=name)
            for ax in axes:
                ax.axhline(1, color='red', linestyle='--', label='Configured limit')
                ax.axhline(.98, color='.4', linestyle=':', label='Margin target')
                ax.set(xticks=np.arange(6), xticklabels=[f'J{k+1}' for k in range(6)])
                ax.legend(fontsize=8)
                ax.grid(axis='y', alpha=.2)
            axes[0].set_title('Dense acceleration / configured limit')
            axes[1].set_title('Dense velocity / configured limit')
            fig.suptitle(f'Episode {ep}: original FPS, subdiv=4; angle-extremum grid enrichment')
            fig.savefig(output/f'ep{ep:03d}.png', dpi=140)
            plt.close(fig)
        print(json.dumps(detail), flush=True)
        (output/'episodes.json').write_text(json.dumps(results, indent=2))

    summary = {}
    for name in datasets:
        records = [r[name] for r in results]
        summary[name] = dict(total_seconds=sum(r['total_seconds'] for r in records),
                             motion_seconds=sum(r['motion_seconds'] for r in records),
                             max_acceleration_ratio=max(max(r['acceleration_ratio']) for r in records),
                             max_velocity_ratio=max(max(r['velocity_ratio']) for r in records),
                             episodes_above_physical_acceleration=sum(not r['physical_acceleration_passed'] for r in records),
                             episodes_above_margin_acceleration=sum(not r['margin_acceleration_passed'] for r in records),
                             episodes_with_failed_grid_nodes=sum(r['max_node_acceleration_ratio'] > 1+1e-6 for r in records),
                             episodes_with_failed_protected_boundaries=sum(r['max_boundary_acceleration_ratio'] > 1+1e-6 for r in records),
                             episodes_with_infeasible_fallback=sum(r['fallbacks'] > 0 for r in records),
                             fallback_count=sum(r['fallbacks'] for r in records),
                             grid_points=sum(r['grid_points'] for r in records),
                             added_points=sum(r['added_points'] for r in records),
                             solver_seconds=sum(r['solver_seconds'] for r in records),
                             min_grid_step_s=min(r['min_grid_step_s'] for r in records))
    # Baseline video streams were already verified in the preceding experiment.
    # Inspect every newly generated stream here, including decoded frame count.
    info = json.loads((modified/'meta/info.json').read_text())
    episode_meta = pq.read_table(modified/'meta/episodes').to_pandas()
    videos = 0
    for _, e in episode_meta.iterrows():
        for camera, spec in info['features'].items():
            if spec['dtype'] != 'video': continue
            path = modified/info['video_path'].format(video_key=camera, chunk_index=int(e[f'videos/{camera}/chunk_index']), file_index=int(e[f'videos/{camera}/file_index']))
            stream = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries', 'stream=nb_read_frames,avg_frame_rate,width,height', '-of', 'json', str(path)]))['streams'][0]
            num, den = map(float, stream['avg_frame_rate'].split('/'))
            assert num/den == 30 and int(stream['nb_read_frames']) == int(e['length'])
            assert [stream['height'], stream['width']] == spec['shape'][:2]
            videos += 1
    manifest = dict(summary=summary, episodes=results, verified_new_video_streams=videos,
                    dense_samples_per_solver_interval=201, fit_fps=-1, source_fps=30, subdiv=4,
                    physical_tolerance_ratio=1e-6, source=str(args.source), baseline=str(args.baseline), extrema=str(modified),
                    source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(__file__).with_name('retime_lerobot.py'), Path(__file__).with_name('retime_extrema.py')]})
    (output/'comparison.json').write_text(json.dumps(manifest, indent=2))
    for name, report in reports.items():
        (output/f'{name}_report.json').write_text(json.dumps(report, indent=2))
    rows = ''.join(f'<tr><td>{r["episode"]}</td><td>{r["baseline"]["motion_seconds"]:.3f} → {r["extrema"]["motion_seconds"]:.3f}</td>'
                   f'<td>{r["extrema"]["added_points"]}</td><td>{100*max(r["baseline"]["acceleration_ratio"]):.3f}% → {100*max(r["extrema"]["acceleration_ratio"]):.3f}%</td>'
                   f'<td>{r["baseline"]["fallbacks"]} → {r["extrema"]["fallbacks"]}</td><td>{"仍超配置上限" if not r["extrema"]["physical_acceleration_passed"] else "配置上限内"}</td></tr>' for r in results)
    measures = [('普通段总耗时（秒）', 'motion_seconds'), ('总播放时长（秒）', 'total_seconds'), ('求解网格节点总数（各段分别计数）', 'grid_points'),
                ('超过配置加速度上限的 episode 数', 'episodes_above_physical_acceleration'), ('超过 0.98 倍求解目标的 episode 数', 'episodes_above_margin_acceleration'),
                ('节点本身超过配置加速度上限的 episode 数', 'episodes_with_failed_grid_nodes'), ('保护接头超过配置加速度上限的 episode 数', 'episodes_with_failed_protected_boundaries'),
                ('发生求解不可行回退的 episode 数', 'episodes_with_infeasible_fallback'), ('不可行回退累计次数', 'fallback_count'), ('串行复核中的拟合与求解耗时（秒，供参考）', 'solver_seconds')]
    overview = ''.join(f'<tr><td>{label}</td><td>{summary["baseline"][key]:.3f}</td><td>{summary["extrema"][key]:.3f}</td></tr>' for label, key in measures)
    figures = ''.join(f'<h2>Episode {ep}</h2><img src="ep{ep:03d}.png" alt="关节速度加速度峰值对比">' for ep in [0, 1, 9, 22, 23, 33])
    conclusion = ('仍有加速度超限，角度极值补点未消除该问题。' if summary['extrema']['episodes_above_physical_acceleration'] else '本次密采样未发现超过配置加速度上限的点；不构成连续区间严格保证。')
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原始 FPS：角度极值补点实验</title>
<style>body{{font:16px/1.75 system-ui;max-width:1200px;margin:30px auto;padding:0 24px;color:#24354b}}h1,h2{{color:#14253a}}table{{border-collapse:collapse;width:100%}}th,td{{padding:9px;border-bottom:1px solid #ddd;text-align:left}}.scroll{{overflow-x:auto}}img{{width:100%}}.notice{{padding:15px;border-left:4px solid #ce8c23;background:#fff6e6}}</style>
<h1>原始 FPS＋关节角极值补点：34 条 episode 对照实验</h1>
<p class="notice"><b>{conclusion}</b>最大加速度占配置上限：{summary['baseline']['max_acceleration_ratio']*100:.3f}% → {summary['extrema']['max_acceleration_ratio']*100:.3f}%。</p>
<p>两组均为原始 30 FPS，fit-fps=-1、subdiv=4、margin=0.98；B 组额外加入最终拟合曲线（包含端点位置修正）的六轴角度极值点。保留原有节点，拟合路径、保护区和关节限值保持一致。不自动补加速度峰值点，也未修改保护边界放宽和不可行回退策略。</p>
<h2>整体结果</h2><div class="scroll"><table><tr><th>指标</th><th>A：原有网格</th><th>B：增加角度极值</th></tr>{overview}</table></div>
<p>配置上限对应 100%；求解目标对应 98%。超限判断容差为比例 0.000001。上表“节点超限”“保护接头超限”和“回退”可能发生在同一 episode，不能把这些数量相加。求解时间是串行复核测量，受机器负载影响。</p>
<h2>逐 episode 对照</h2><div class="scroll"><table><tr><th>Episode</th><th>普通段耗时 A→B（秒）</th><th>新增节点</th><th>最大加速度占上限 A→B</th><th>回退次数 A→B</th><th>B 组结果</th></tr>{rows}</table></div>
<p>验证：34 条轨迹重算结果与实际导出状态、action 和帧映射逐值一致；原有网格全部保留，极值点加入网格；两组路径及其一、二阶导数逐值一致；保护帧保持原始状态且两组一致。每个小区间独立密采样 201 点，包含节点左右两侧，检查点不参与优化。{videos} 个新视频检查了帧数、帧率和分辨率。</p>
<p>本页限值统计针对普通运动段的解析轨迹。保护段原始运动、接头速度跳变及碰撞仍需单独检查；本实验只评估角度极值补点的作用，不代表完整可执行性验收。</p>
{figures}<p><a href="comparison.json">完整数值与最严重超限位置</a> · <a href="extrema_report.json">新增网格节点与各关节极值清单</a></p></html>'''
    (output/'report.html').write_text(html, encoding='utf-8')
    print(json.dumps(dict(summary=summary, videos=videos)), flush=True)


if __name__ == '__main__':
    main()
