#!/usr/bin/env python3
"""Approach-stage metrics for learned rollouts: j1 overshoot, per-joint phase desync, alignment.

TOL_REEVAL_RESULTS.md traced every B1/F0 failure to the base joint j1 sweeping past the
teacher's stop angle while j3/j4 (descent) lag, so the gripper lands 29-46 mm beside the
cube and one finger strikes it. These metrics read that directly from signals.npz, before
and independent of any gripper physics:

  j1_min_deg / j1_overshoot_deg  lowest j1 and how far below the teacher's stop angle
  phase_gap_2s_s                 teacher-time of j1 minus teacher-time of j3 at 2.0 s;
                                 >0 means the base swing runs ahead of the descent
  horiz_err_mm                   gripper_base-to-cube horizontal distance at first contact,
                                 else at the lowest gripper_base point; <=9 mm can straddle
  approach_ok                    horiz_err_mm <= 9

    python3 experiments/vla/approach_metrics.py <run_dir> [<run_dir> ...] [--json out.json]

A run_dir is any folder holding <model>/<condition>_<nn>/ episode folders.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src/mycobot_280_gazebo'))
from mycobot_280_gazebo.kinematics import forward

TEACHER=ROOT/'experiments/vla/artifacts/b_series_20261118/rephased_m1/episodes/S0_00'
STRADDLE_MM=9.0  # (43.4 mm max pad gap - 25 mm cube) / 2
PHASE_AT_S=2.0


def active(d):
    j=np.load(d/'signals.npz')['joints'];m=json.loads((d/'metadata.json').read_text())
    a=j[j[:,1]>=m['ready_sim']];return a[:,1]-m['ready_sim'],a,m['ready_sim']


T_T,T_A,_=active(TEACHER);T_DEG=np.degrees(T_A[:,3:9]);SWEEP=T_T<=7.0  # approach only, before grasp/lift
J1_STOP=float(T_DEG[SWEEP,0].min())


def teacher_time(k,value):
    """First teacher time at which joint k passes `value` during the approach; nan if never."""
    v=T_DEG[SWEEP,k];t=T_T[SWEEP];hit=np.flatnonzero((v[:-1]-value)*(v[1:]-value)<=0)
    return float(t[hit[0]]) if len(hit) else float('nan')


def episode(d):
    t,a,ready=active(d);deg=np.degrees(a[:,3:9])
    r=json.loads((d/'result.json').read_text());ex=r['execution'];ev=r['evaluation']
    c=json.loads((d/'contacts.json').read_text());first=c[0]['stamp'] if c else None
    gb=np.array([forward(q)[:3,3] for q in a[:,3:9]])
    obj=np.load(d/'evaluation/object.npy');cube=np.column_stack([np.interp(a[:,0],obj[:,0],obj[:,k]) for k in (1,2,3)])
    i=int(np.argmin(abs(a[:,1]-first))) if first is not None else int(np.argmin(gb[:,2]))
    horiz=float(np.linalg.norm((gb[i]-cube[i])[:2])*1000)
    phase=None
    if t[-1]>=PHASE_AT_S:
        k=int(np.argmin(abs(t-PHASE_AT_S)));phase=teacher_time(0,deg[k,0])-teacher_time(2,deg[k,2])
    return dict(episode=f'{d.parent.name}/{d.name}',reason=ex['reason'],elapsed_s=float(t[-1]),
                attach=any(e.get('event')=='attach' for e in ev['events']),success=bool(ev['success']),
                first_contact_s=None if first is None else float(first-ready),
                contact_sides=sorted({x['side'] for x in c}),
                j1_min_deg=float(deg[:,0].min()),j1_overshoot_deg=float(J1_STOP-deg[:,0].min()),
                phase_gap_2s_s=None if phase is None or np.isnan(phase) else float(phase),
                horiz_err_mm=horiz,gb_at_mm=(gb[i]*1000).round(1).tolist(),min_gb_z_mm=float(gb[:,2].min()*1000),
                approach_ok=horiz<=STRADDLE_MM,max_g=float(a[:,9].max()))


def collect(run):
    return [episode(d) for d in sorted(Path(run).glob('*/*_[0-9][0-9]')) if (d/'result.json').exists()]


def table(rows):
    f=lambda v,s='{:.1f}':'—' if v is None else s.format(v)
    print(f"{'episode':26s} {'reason':22s} {'j1min':>6s} {'over':>6s} {'gap2s':>6s} {'horiz':>6s} {'ok':>3s} {'contact':>8s} attach")
    for r in rows:
        print(f"{r['episode']:26s} {str(r['reason']):22s} {f(r['j1_min_deg']):>6s} {f(r['j1_overshoot_deg']):>6s} "
              f"{f(r['phase_gap_2s_s'],'{:.2f}'):>6s} {f(r['horiz_err_mm']):>6s} {'Y' if r['approach_ok'] else 'n':>3s} "
              f"{f(r['first_contact_s'],'{:.2f}'):>8s} {r['attach']}")


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('runs',nargs='+');p.add_argument('--json',type=Path);a=p.parse_args()
    out={}
    for run in a.runs:
        rows=collect(run);out[str(run)]=rows;print(f'\n== {run}  (teacher j1 stop {J1_STOP:.1f} deg)');table(rows)
    if a.json:a.json.write_text(json.dumps(dict(teacher=str(TEACHER),j1_stop_deg=J1_STOP,straddle_mm=STRADDLE_MM,runs=out),indent=2))
