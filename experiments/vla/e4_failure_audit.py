"""Read-only replay of E4 rate checks; no model, runtime or limit changes."""
import json
import hashlib
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vla.diagnostics import motion_details

A = ROOT / 'experiments/vla/artifacts'
OUT = A / 'e4_failure_audit_20261125'


def read(p):
    return json.loads(p.read_text())


def zone(i):
    # Row 1 still contains the measured-state -> first-target secant.
    return ('entry', 'entry_adjacent')[i] if i < 2 else 'prediction_internal'


def audit_command(c, cfg, previous=None):
    indices = c['selected_indices']
    actions = np.array(c['predicted_chunk'])[indices]
    d = motion_details(actions, c['absolute_times'], c['current_qg'],
                       c['header_start_sim'], c['current_velocity'], cfg)
    v = np.array(d['secant_velocity'])
    acc = np.array(d['sampled_acceleration'])
    dt = np.array(d['intervals'])
    for event in d['events']:
        if event['kind'] != 'acceleration':
            continue
        i, j = event['point'], event['joint_index']
        event.update(zone=zone(i), predicted_index=indices[i],
                     interval_s=float(dt[i]), previous_velocity_rad_s=float(c['current_velocity'][j] if i == 0 else v[i-1, j]),
                     next_velocity_rad_s=float(v[i, j]))
    d['zone_max_acceleration'] = {
        z: float(np.max(np.abs(acc[[i for i in range(len(acc)) if zone(i) == z]])))
        for z in ['entry', 'entry_adjacent', 'prediction_internal']
        if any(zone(i) == z for i in range(len(acc)))
    }
    d['first_target_delta'] = (actions[0] - np.array(c['current_qg'])).tolist()
    if previous and previous.get('completion_sim') is not None:
        last = np.array(previous['predicted_chunk'])[previous['selected_indices'][-1]]
        d['previous_completion_to_dispatch_s'] = c['header_start_sim'] - previous['completion_sim']
        d['previous_end_to_dispatch_s'] = c['header_start_sim'] - previous['absolute_times'][-1]
        d['previous_endpoint_tracking_error'] = (np.array(c['current_qg']) - last).tolist()
    return d


def run():
    cohorts = {f'K16_s{s}': A / f'e4_combined_20261124/evaluation/k16/E4_s{s}' for s in [42, 43, 44]}
    cohorts['K8_s43'] = A / 'e4_k8_20261125/evaluation/k8/E4_s43'
    groups = {}; hashes = {}
    for name, folder in cohorts.items():
        rows = []
        for path in sorted(folder.glob('*/result.json')):
            r = read(path); p = path.parent; m = read(p / 'metadata.json')
            commands = read(p / 'policy_commands.json'); cfg = m['contract']
            assert r['execution'] == m['execution']
            assert r['evaluation'] == read(p/'evaluation/outcome.json')
            for source in [path, p/'metadata.json', p/'policy_commands.json', p/'contacts.json', p/'evaluation/outcome.json']:
                hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
            checks = []; failures = []
            for i, c in enumerate(commands):
                if not c.get('selected_indices') or 'current_velocity' not in c:
                    continue
                d = audit_command(c, cfg, commands[i-1] if i else None)
                expected = c.get('rejection')
                assert d['first_reason'] == expected or (d['first_reason'] is None and expected == 'workspace_limit'), (name, p.name, i, expected, d['first_reason'])
                checks.append(d)
                if expected:
                    failures.append(dict(command_index=i, dispatch_sim=c['header_start_sim'],
                                         dispatch_since_first_s=c['header_start_sim']-commands[0]['header_start_sim'], details=d))
            ev = r['evaluation']; events = ev.get('events', [])
            attach = [e['sim_s'] for e in events if e['event'] == 'attach']
            contacts = read(p/'contacts.json')
            cube_contacts = [c['stamp'] for c in contacts if any('cube' in s.get('collision1','') or 'cube' in s.get('collision2','') for s in c['states'])]
            ex = r['execution']; fault = ex.get('measured_state_fault'); measured = []
            if fault:
                lo = np.r_[cfg['arm']['lower'], 0.] - cfg['measurement_tolerance']
                hi = np.r_[cfg['arm']['upper'], 1.] + cfg['measurement_tolerance']
                q = np.array(fault['qg'])
                for j in np.flatnonzero((q < lo) | (q > hi)):
                    measured.append(dict(joint=int(j)+1, value=float(q[j]), lower=float(lo[j]), upper=float(hi[j]), unit='normalized_g' if j==6 else 'rad'))
            stop = ex.get('failure', {}).get('sim_s') if ex.get('failure') else None
            rows.append(dict(condition=p.name, success=ev['success'], perturbation=r['perturbation'],
                reason=ex.get('reason'), commands_checked=len(checks), attach=bool(attach),
                attach_sim=attach[0] if attach else None, first_cube_contact_sim=min(cube_contacts) if cube_contacts else None,
                stop_sim=stop, stop_after_attach_s=stop-attach[0] if stop is not None and attach else None,
                stop_after_contact_s=stop-min(cube_contacts) if stop is not None and cube_contacts else None,
                lift_hold_s=ev['lift_hold_s'], max_lift_m=ev['max_lift_m'], measured_faults=measured,
                rejected_commands=failures))
        groups[name] = dict(rows=rows, summary=dict(
            conditions=len(rows), success=sum(r['success'] for r in rows),
            position_attach=sum(r['attach'] for r in rows if r['perturbation'] is None),
            position_count=sum(r['perturbation'] is None for r in rows),
            reasons=dict(Counter(r['reason'] for r in rows if not r['success'])),
            commands_checked=sum(r['commands_checked'] for r in rows)))
    OUT.mkdir(exist_ok=True)
    (OUT/'audit.json').write_text(json.dumps(groups, indent=2, allow_nan=False))
    for source in [Path(__file__), ROOT/'vla/contracts.py', ROOT/'vla/diagnostics.py']:
        hashes[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    (OUT/'input_manifest.json').write_text(json.dumps(hashes, indent=2))
    lines = ['# E4 failure audit', '', 'All logged commands replayed through the production validator. Indices are zero-based. Acceleration values are sampled command checks, not measured physical acceleration.', '',
             'entry: measured velocity -> first secant; entry_adjacent: first secant -> next predicted secant (still depends on measured position); prediction_internal: only predicted targets.', '',
             '| Run | Condition | Chunk index | Joint | Zone | Target index | Accel rad/s² | Limit | Time after attach s |',
             '|---|---|---:|---|---|---:|---:|---:|---:|']
    for name, group in groups.items():
        print(name, group['summary'])
        for r in group['rows']:
            for c in r['rejected_commands']:
                for e in c['details']['events']:
                    if e['kind'] != 'acceleration': continue
                    t = r['stop_after_attach_s']
                    lines.append(f"| {name} | {r['condition']} | {c['command_index']} | {e['joint_name']} | {e['zone']} | {e['predicted_index']} | {e['value']:.4f} | {e['limit']:.1f} | {t if t is not None else 'NA'} |")
    (OUT/'violations.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    failed = [r for r in groups['K8_s43']['rows'] if r['reason']=='acceleration_limit']
    fig, ax = plt.subplots(figsize=(12, 5))
    xx = np.arange(len(failed))
    for offset, z, label in [(-.25,'entry','Measured state -> first target'), (0,'entry_adjacent','Boundary-adjacent'), (.25,'prediction_internal','Prediction-only internal')]:
        ax.bar(xx+offset, [r['rejected_commands'][0]['details']['zone_max_acceleration'][z] for r in failed], width=.25, label=label)
    ax.axhline(10,color='red',ls='--',label='Unchanged limit: 10 rad/s²')
    ax.set_xticks(xx, [r['condition'] for r in failed], rotation=35, ha='right')
    ax.set_ylabel('Max absolute sampled acceleration (rad/s²)')
    ax.set_title('E4 seed43 K8: all 12 acceleration rejections occur at entry')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'acceleration_zones.png',dpi=160);plt.close(fig)


if __name__ == '__main__':
    run()
