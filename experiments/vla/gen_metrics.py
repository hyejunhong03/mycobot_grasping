#!/usr/bin/env python3
"""Summarise gen_eval rollouts: outcome, approach alignment, and j1 overshoot vs the scene's teacher.

horiz_err_mm is the gripper_base-to-cube horizontal distance at first contact (else at the
lowest gripper_base point), as in approach_metrics.py. j1 overshoot uses the rephased teacher
of the same scene (S0/S1/S2); unseen positions have no teacher, so only j1_min is given.

    python3 experiments/vla/gen_metrics.py [--root artifacts/gen_eval_20261120] [--json out.json]
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import approach_metrics as am

R=Path(__file__).resolve().parent/'artifacts/gen_eval_20261120'
TEACHERS=Path(__file__).resolve().parent/'artifacts/b_series_20261118/rephased_m1/episodes'


def teacher_stop(scene):
    t,a,_=am.active(TEACHERS/f'{scene}_00');return float(np.degrees(a[t<=7.0,3]).min())


def summarise(d):
    r=json.loads((d/'result.json').read_text());ex=r['execution'];ev=r['evaluation']
    row=dict(variant=d.parent.parent.name,model=d.parent.name,condition=d.name,object_xy=r.get('object_xy'),perturbation=r.get('perturbation'),
             reason=ex.get('reason'),success=bool(ev.get('success')),chunks=ex.get('chunks'))
    if ex.get('reason')=='setup_not_visible':return row
    m=am.episode(d)
    row.update(attach=m['attach'],first_contact_s=m['first_contact_s'],contact_sides=m['contact_sides'],horiz_err_mm=m['horiz_err_mm'],
               j1_min_deg=m['j1_min_deg'],elapsed_s=m['elapsed_s'],max_lift_mm=1000*ev.get('max_lift_m',float('nan')),
               place_err_mm=1000*ev.get('final_place_error_m',float('nan')))
    scene=r.get('scene')
    if r.get('condition','').startswith(('S','q','j')) and scene in ('S0','S1','S2'):
        row['j1_overshoot_deg']=teacher_stop(scene)-m['j1_min_deg']
    return row


def collect(root):
    return [summarise(d) for d in sorted(Path(root).glob('*/*/*')) if (d/'result.json').exists()]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=R);p.add_argument('--json',type=Path);a=p.parse_args()
    rows=collect(a.root);f=lambda v,s='{:.1f}':'—' if v is None else s.format(v)
    print(f"{'variant':6s} {'model':5s} {'condition':14s} {'ok':3s} {'att':3s} {'horiz':>6s} {'j1min':>6s} {'over':>6s} {'lift':>6s} {'place':>6s}  reason")
    for r in rows:
        print(f"{r['variant']:6s} {r['model']:5s} {r['condition']:14s} {'Y' if r['success'] else 'n':3s} {'Y' if r.get('attach') else 'n':3s} "
              f"{f(r.get('horiz_err_mm')):>6s} {f(r.get('j1_min_deg')):>6s} {f(r.get('j1_overshoot_deg')):>6s} {f(r.get('max_lift_mm')):>6s} {f(r.get('place_err_mm')):>6s}  {r['reason']}")
    if a.json:a.json.write_text(json.dumps(rows,indent=2))
