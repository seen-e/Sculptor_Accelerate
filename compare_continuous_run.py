"""All-episode strict planning trial; rejected episodes are never exported as data."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import html
import json
from pathlib import Path
import runpy
import sys
import time
import numpy as np
import pyarrow.parquet as pq
from compare_grid_extrema import check_segments
from retime_continuous import ContinuousPlanningError


def trial(job):
    ep, state, action, times, outdir = job
    sys.argv = ['retime_lerobot.py', '--no-config', '--src', 'unused', '--continuous-limits']
    m = runpy.run_path(str(Path(__file__).with_name('retime_lerobot.py')), run_name='continuous_trial')
    fn = m['retime_episode']
    planner = fn.__globals__['retime_stretch']
    segments = []
    def capture(path, bp, ts, fa, fb, fixed_start, fixed_end, fps):
        result = planner(path, bp, ts, fa, fb, fixed_start, fixed_end, fps)
        s, x, u, n, c, failures, _ = result
        segments.append(dict(path=path, s=s, x=x, u=u, c=c, failures=failures,
                             fixed_start=fixed_start, fixed_end=fixed_end, duration=n/fps,
                             audit=path.continuous_audit))
        return result
    fn.__globals__['retime_stretch'] = capture
    start = time.perf_counter()
    r = dict(episode=ep)
    try:
        output = fn(state, action, 30., source_time_s=times)
        dense = check_segments(segments, m['V'], m['A'], m['args'].margin)
        if not dense['margin_acceleration_passed'] or max(dense['velocity_ratio']) > .98+1e-6:
            raise AssertionError('independent dense verification disagrees with solver')
        # Protected rows must still be the measured rows, including boundary rows.
        prot, orig = output['protected'], output['orig_frame']
        np.testing.assert_array_equal(output['state'][prot], state[orig[prot]].astype(np.float32))
        fd = {}
        for key in ['state', 'action']:
            q = output[key][:, :6].astype(float)
            acc = abs(np.diff(q, n=2, axis=0))*30**2/m['A']
            fd[key+'_fd_acceleration_ratio'] = float(acc.max(initial=0))
            near = prot[:-2] | prot[1:-1] | prot[2:]
            fd[key+'_near_protection_fd_acceleration_ratio'] = float(acc[near].max(initial=0))
            joins = (prot[:-2] != prot[1:-1]) | (prot[1:-1] != prot[2:])
            fd[key+'_join_fd_acceleration_ratio'] = float(acc[joins].max(initial=0))
            protected_only = prot[:-2] & prot[1:-1] & prot[2:]
            fd[key+'_protected_only_fd_acceleration_ratio'] = float(acc[protected_only].max(initial=0))
        r.update(passed=True, **dense, **fd, frames=len(output['state']),
                 total_seconds=len(output['state'])/30., motion_seconds=sum(s['duration'] for s in segments),
                 stats={key:sum(s['audit'][key] for s in segments) for key in
                        ['backward_passes','forward_checks','bisection_steps','local_feasible_searches','added_constraints','fallback_count',
                         'bisection_u_early_stops','candidate_cache_hits','candidate_warm_starts']}, bisection_u_tol=m['args'].bisection_u_tol)
        np.savez_compressed(Path(outdir)/f'ep{ep:03d}.npz', **{k:output[k] for k in ['state','action','src_t','orig_frame','protected','sdot']})
        (Path(outdir)/f'ep{ep:03d}_plans.json').write_text(json.dumps([s['audit'] for s in segments]))
    except ContinuousPlanningError as exc:
        r.update(passed=False, error=str(exc), details=exc.details, completed_segments=len(segments))
    r['elapsed_s'] = time.perf_counter()-start
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--baseline', type=Path, required=True, help='Prior comparison episodes.json')
    p.add_argument('--episodes', type=int, nargs='*')
    p.add_argument('--render-only', action='store_true', help='Render saved results without rerunning planning')
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    jobs = []
    if not args.render_only:
        table = pq.read_table(args.source/'data').to_pandas()
        for ep in sorted(table.episode_index.unique()):
            if args.episodes and ep not in args.episodes: continue
            rows = table[table.episode_index == ep].sort_values('frame_index')
            jobs.append((int(ep), np.stack(rows['observation.state']).astype(float),
                         np.stack(rows['action']).astype(float), rows.timestamp.to_numpy().astype(float), str(args.run)))
    results = []
    with ProcessPoolExecutor(4) as pool:
        for f in as_completed([pool.submit(trial, job) for job in jobs]):
            r = f.result(); results.append(r)
            print(json.dumps(r), flush=True)
            (args.run/'episodes.json').write_text(json.dumps(sorted(results, key=lambda x:x['episode']), indent=2))
    if args.render_only:
        results = json.loads((args.run/'episodes.json').read_text())
    results.sort(key=lambda r:r['episode'])
    baseline = {r['episode']:r['baseline'] for r in json.loads(args.baseline.read_text())}
    passed = [r for r in results if r['passed']]
    summary = dict(tested=len(results), passed=len(passed), rejected=len(results)-len(passed),
                   passed_episode_ids=[r['episode'] for r in passed],
                   rejected_episode_ids=[r['episode'] for r in results if not r['passed']],
                   baseline_motion_seconds_same_accepted_episodes=sum(baseline[r['episode']]['motion_seconds'] for r in passed),
                   strict_motion_seconds_accepted_episodes=sum(r['motion_seconds'] for r in passed),
                   max_dense_acceleration_ratio_to_configured_limit=max((max(r['acceleration_ratio']) for r in passed),default=None),
                   bisection_steps=sum(r['stats']['bisection_steps'] for r in passed),
                   accepted_episodes_with_output_state_fd_above_configured_limit=sum(r['state_fd_acceleration_ratio']>1+1e-6 for r in passed),
                   accepted_episodes_with_state_join_fd_above_limit=sum(r.get('state_join_fd_acceleration_ratio',0)>1+1e-6 for r in passed),
                   accepted_episodes_with_action_join_fd_above_limit=sum(r.get('action_join_fd_acceleration_ratio',0)>1+1e-6 for r in passed))
    (args.run/'summary.json').write_text(json.dumps(summary, indent=2))
    rows = []
    for r in results:
        ep = r['episode']; b = baseline[ep]
        if r['passed']:
            cells = [ep, '普通段通过', f"{b['motion_seconds']:.3f} → {r['motion_seconds']:.3f}",
                     f"{max(b['acceleration_ratio']):.6f} → {max(r['acceleration_ratio']):.6f}",
                     r['stats']['bisection_steps'], f"{r['state_fd_acceleration_ratio']:.3f}",
                     f"接头 state / action：{r.get('state_join_fd_acceleration_ratio',0):.3f} / {r.get('action_join_fd_acceleration_ratio',0):.3f}"]
        else:
            cells = [ep, '拒绝输出', '—', f"{max(b['acceleration_ratio']):.6f} → 无结果", '—', '—', r['error']+' '+json.dumps(r['details'])]
        rows.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in cells)+'</tr>')
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>连续约束与倍率二分测试</title>
<style>body{font:16px/1.6 system-ui;margin:36px;color:#203040;background:#f4f7fa}table{border-collapse:collapse;background:white;width:100%}td,th{padding:10px;border:1px solid #ccd6df;text-align:left}td:last-child{max-width:380px;overflow-wrap:anywhere}pre{white-space:pre-wrap;background:#e5edf5;padding:20px}.notice{background:#fff0cb;padding:18px}</style>
<h1>连续约束：向最大合格倍率二分</h1><p>原始 30 FPS，fit-fps=-1，subdiv=4，margin=0.98，原有拟合路径和基础网格保持不变。新增开关 --continuous-limits；默认关闭。</p>
<p>固定当前节点倍率，在已确认合格的较低下一节点倍率与已确认超限的较高倍率之间二分。每次检查六轴整段的多项式极值；局部无解时新增约束并重算后向。无可行解则拒绝，不放宽限值、不输出回退轨迹。对齐 30 FPS 后重新检查。</p>
<p class="notice">“普通段通过”仅表示普通段连续曲线满足限值，不能视为整条 episode 可直接上机。保护段原始运动、保护接头的速度跳变以及最终 state/action 离散输出仍须单独检查。表中 state 二阶差分是输出参考检查，不是实测物理加速度。未运行机器人或碰撞仿真；无视频导出。</p>
<p>独立验证：每个细分区间重新取 201 个点，用路径解析导数计算速度和加速度。加速度比例以配置 Amax 为分母，目标为 0.98；数值容差 2×10⁻⁸。耗时只比较同一组成功 episode。</p><pre>SUMMARY</pre>
<table><tr><th>Episode</th><th>结果</th><th>搬运耗时 s：基线 → 新版</th><th>普通段峰值 / Amax</th><th>二分次数</th><th>输出 state 差分峰值 / Amax</th><th>接头差分比例 / 拒绝原因</th></tr>ROWS</table>
<p><a href="episodes.json">逐 episode 结果 JSON</a> · <a href="summary.json">汇总 JSON</a></p></html>'''
    human_summary = (f"测试 {len(results)} 个 episode：普通段通过 {len(passed)} 个，拒绝输出 {len(results)-len(passed)} 个。\n"
        f"拒绝的 episode：{summary['rejected_episode_ids']}\n"
        f"同一组通过 episode 的搬运耗时：{summary['baseline_motion_seconds_same_accepted_episodes']:.3f} → {summary['strict_motion_seconds_accepted_episodes']:.3f} 秒。\n"
        f"普通段密采样最大加速度 / Amax：{summary['max_dense_acceleration_ratio_to_configured_limit']}；目标 ≤ 0.98。\n"
        f"输出 state 差分仍超配置限值：{summary['accepted_episodes_with_output_state_fd_above_configured_limit']} 个 episode。\n"
        f"其中接头 state 差分超限：{summary['accepted_episodes_with_state_join_fd_above_limit']} 个；接头 action 差分超限：{summary['accepted_episodes_with_action_join_fd_above_limit']} 个。")
    (args.run/'report.html').write_text(page.replace('SUMMARY',html.escape(human_summary)).replace('ROWS',''.join(rows)),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__ == '__main__':
    main()
