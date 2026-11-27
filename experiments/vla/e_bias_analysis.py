#!/usr/bin/env python3
"""Re-check the E-series position response against measured Teacher j1 instead of the 3-point fit.

The report slope uses required j1 = 19.7 + 1.21*atan2(y,x) deg, fitted to the S0/S1/S2 Teacher
stops. That ignores the x dependence (gripper offset from the base axis). Here the Teacher j1
minimum after ready_sim (the same definition e_report.py uses for rollouts) is taken from all 20
M3 nominal grid episodes (_00) and fitted with [1, x, y, xy, y^2]. Each unperturbed rollout is then
compared to that fit: slope, mean signed error (bias), MAE, and per-position signed error. j1 at
the first attach event is reported too, to show how far from the Teacher grasp angle an attach
still counts as success.

Grasp-point error: j1 sets the lateral (tangential) gripper position almost alone, because
j2-j4 pitch in the vertical plane that rotates with j1 (radius and height only), j6 turns the
gripper about the vertical axis and j5 stays near zero. So the gripper_base position from
forward kinematics, at the first attach (else first finger-cube contact, else the lowest point in the approach window), is split into radial and
tangential components relative to the cube direction from the base, minus the Teacher's own
mean offset on the grid (about +8.5 mm radial, 0 mm tangential).

    python3 experiments/vla/e_bias_analysis.py
"""
import glob,json,math,os
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/mycobot_280_gazebo'))
from mycobot_280_gazebo.kinematics import forward

A=Path(__file__).resolve().parent/'artifacts';E=A/'e_series_20261123';E4=A/'e4_combined_20261124';OUT=E/'bias_analysis.json'
MATCHED=A/'e_matched_seeds_20261124'
MATCHED_MODELS=['E2_s43','E2_s44','E3_dropout_s43','E3_dropout_s44']
MODELS=['B1','C0','C1','E1','E2','E3_dropout','E3_noise','E4_s42','E4_s43','E4_s44']+MATCHED_MODELS
APPROACH_S=15.0
feat=lambda x,y:np.array([1,x,y,x*y,y*y])


def grasp_point(folder,xy,events):
    """Radial/tangential gripper_base minus cube offset (mm) and which instant was used.

    First attach; else first finger-cube contact (contacts.json); else the lowest gripper_base
    point within the approach window (Teacher attaches 11.1-12.2 s after ready_sim). Without the
    window, a run that never grasps finds its lowest point at the place target instead."""
    j=np.load(Path(folder,'signals.npz'))['joints'];m=json.loads(Path(folder,'metadata.json').read_text());a=j[j[:,1]>=m['ready_sim']][::5]
    gb=np.array([forward(q)[:3,3] for q in a[:,3:9]]);t=[e['sim_s'] for e in events if e.get('event')=='attach']
    cp=Path(folder,'contacts.json');contacts=json.loads(cp.read_text()) if cp.exists() else []
    if t:i=int(np.argmin(abs(a[:,1]-t[0])));at='attach'
    elif contacts:i=int(np.argmin(abs(a[:,1]-contacts[0]['stamp'])));at='first_contact'
    else:
        w=np.flatnonzero(a[:,1]-m['ready_sim']<=APPROACH_S);i=int(w[np.argmin(gb[w,2])]);at='lowest_in_approach'
    cube=np.array(xy,float);u=cube/np.linalg.norm(cube);v=np.array([-u[1],u[0]]);e=(gb[i,:2]-cube)*1000
    return float(e@u),float(e@v),at


def teacher_grid():
    rows=[]
    for p in sorted(glob.glob(str(A/'m3_expand_20261123/episodes/G*_00'))):
        m=json.loads(Path(p,'metadata.json').read_text());j=np.load(Path(p,'signals.npz'))['joints']
        ev=json.loads(Path(p,'evaluation/outcome.json').read_text()).get('events',[]);t=[e['sim_s'] for e in ev if e.get('event')=='attach']
        rad,tan,_=grasp_point(p,m['object_xy'],ev)
        rows.append(dict(episode=os.path.basename(p),xy=m['object_xy'],grasp_radial_mm=rad,grasp_tangential_mm=tan,j1_min_deg=math.degrees(j[j[:,1]>=m['ready_sim'],3].min()),
                         j1_attach_deg=math.degrees(j[np.searchsorted(j[:,1],t[0]),3]) if t else None))
    X=np.array([feat(*r['xy']) for r in rows]);y=np.array([r['j1_min_deg'] for r in rows]);c=np.linalg.lstsq(X,y,rcond=None)[0]
    return rows,c,float(np.abs(X@c-y).max())


def folder(model,cond):
    if model in ('B1','C0','C1'):return A/'gen_eval_20261120/k16'/model/cond
    return (MATCHED if model in MATCHED_MODELS else E4 if model.startswith('E4') else E)/'evaluation/k16'/model/cond


def grasp_error(model,cond,xy,off):
    f=folder(model,cond)
    if not (f/'signals.npz').exists():return None
    r=json.loads((f/'result.json').read_text());rad,tan,at=grasp_point(f,xy,r['evaluation'].get('events',[]))
    return dict(radial_mm=round(rad-off[0],1),tangential_mm=round(tan-off[1],1),at=at)


def attach_j1(model,cond):
    f=folder(model,cond)
    if not (f/'result.json').exists():return None
    r=json.loads((f/'result.json').read_text());ev=[e for e in r['evaluation'].get('events',[]) if e.get('event')=='attach']
    if not ev or not (f/'signals.npz').exists():return None
    j=np.load(f/'signals.npz')['joints'];return math.degrees(j[np.searchsorted(j[:,1],ev[0]['sim_s']),3])


def grasp_response(rollouts,positions):
    """Response of the gripper aim point to the cube position, in base polar coordinates.

    aim = gripper_base minus the Teacher's grasp offset, so the Teacher itself gives aim = cube.
    Tangential: regress aim azimuth on cube azimuth (slope 1 = follows the cube sideways; 0 =
    same azimuth everywhere). Radial: regress aim radius on cube radius. Bias is the mean error,
    scatter the standard deviation of the error around that bias (bias-free spread). The cube
    radius only spans 150-196 mm here, so the radial slope is less well determined."""
    cr=[];ca=[];er=[];et=[]
    for r in rollouts:
        g=positions[r['condition']]['grasp']
        if not g:continue
        x,y=r['object_xy'];rr=math.hypot(x,y)*1000;cr.append(rr);ca.append(math.degrees(math.atan2(y,x)));er.append(g['radial_mm']);et.append(g['tangential_mm'])
    cr,ca,er,et=map(np.array,(cr,ca,er,et));aim_a=ca+np.degrees(et/cr)
    return dict(grasp_tangential_slope=float(np.polyfit(ca,aim_a,1)[0]),grasp_radial_slope=float(np.polyfit(cr,cr+er,1)[0]),
                grasp_radial_bias_mm=float(er.mean()),grasp_tangential_scatter_mm=float(et.std()),grasp_radial_scatter_mm=float(er.std()),
                cube_azimuth_range_deg=[float(ca.min()),float(ca.max())],cube_radius_range_mm=[float(cr.min()),float(cr.max())])


def main():
    grid,c,resid=teacher_grid();need=lambda xy:float(feat(*xy)@c)
    off=(float(np.mean([r['grasp_radial_mm'] for r in grid])),float(np.mean([r['grasp_tangential_mm'] for r in grid])))
    s=json.loads((E/'summary.json').read_text())
    if (E4/'summary.json').exists():s.update({k:v for k,v in json.loads((E4/'summary.json').read_text()).items() if k.startswith('E4')})
    if (MATCHED/'summary.json').exists():s.update({k:v for k,v in json.loads((MATCHED/'summary.json').read_text()).items() if k in MATCHED_MODELS})
    out=dict(teacher_grasp_offset_mm=off,teacher_grid=grid,teacher_fit_coef=c.tolist(),teacher_fit_max_residual_deg=resid,models={})
    for m in MODELS:
        if not s.get(m,{}).get('rollouts'):continue
        rs=[r for r in s[m]['rollouts'] if not r['perturbation'] and r.get('j1_min_deg') is not None]
        n=np.array([need(r['object_xy']) for r in rs]);g=np.array([r['j1_min_deg'] for r in rs]);e=g-n
        out['models'][m]=dict(slope_vs_teacher=float(np.polyfit(n,g,1)[0]),slope_report=s[m]['j1_response_slope'],bias_deg=float(e.mean()),mae_deg=float(np.abs(e).mean()),
            positions={r['condition']:dict(need_deg=round(float(nn),2),j1_min_deg=round(r['j1_min_deg'],2),error_deg=round(float(ee),2),success=r['success'],
                       j1_attach_deg=attach_j1(m,r['condition']),
                       grasp=grasp_error(m,r['condition'],r['object_xy'],off)) for r,nn,ee in zip(rs,n,e)})
        g=[v['grasp'] for v in out['models'][m]['positions'].values() if v['grasp']]
        if g:out['models'][m].update(grasp_cases=len(g),grasp_tangential_bias_mm=float(np.mean([x['tangential_mm'] for x in g])),grasp_tangential_mae_mm=float(np.mean([abs(x['tangential_mm']) for x in g])),
                                     grasp_radial_mae_mm=float(np.mean([abs(x['radial_mm']) for x in g])),grasp_horizontal_mae_mm=float(np.mean([math.hypot(x['radial_mm'],x['tangential_mm']) for x in g])))
        if g:out['models'][m].update(grasp_response(rs,out['models'][m]['positions']))
    OUT.write_text(json.dumps(out,indent=2))
    print(f'teacher fit max residual {resid:.2f} deg')
    print(f"{'model':11s} {'slope':>6s} {'report':>6s} {'bias':>6s} {'MAE':>5s}")
    for m,v in out['models'].items():print(f"{m:11s} {v['slope_vs_teacher']:6.2f} {v['slope_report']:6.2f} {v['bias_deg']:+6.1f} {v['mae_deg']:5.1f}")
    print(f"\nteacher grasp offset radial {off[0]:+.1f} / tangential {off[1]:+.1f} mm")
    print(f"{'model':11s} {'n':>2s} {'tan bias':>8s} {'|tan|':>6s} {'|rad|':>6s} {'|xy|':>6s}  (mm, vs Teacher offset)")
    for m,v in out['models'].items():
        if 'grasp_cases' in v:print(f"{m:11s} {v['grasp_cases']:2d} {v['grasp_tangential_bias_mm']:+8.1f} {v['grasp_tangential_mae_mm']:6.1f} {v['grasp_radial_mae_mm']:6.1f} {v['grasp_horizontal_mae_mm']:6.1f}")
    print(f"\ngrasp response (aim point vs cube): slope 1 = follows the cube; bias/scatter mm")
    print(f"{'model':11s} {'tan slope':>9s} {'tan bias':>8s} {'tan sd':>6s} {'rad slope':>9s} {'rad bias':>8s} {'rad sd':>6s}")
    for m,v in out['models'].items():
        if 'grasp_tangential_slope' in v:print(f"{m:11s} {v['grasp_tangential_slope']:9.2f} {v['grasp_tangential_bias_mm']:+8.1f} {v['grasp_tangential_scatter_mm']:6.1f} {v['grasp_radial_slope']:9.2f} {v['grasp_radial_bias_mm']:+8.1f} {v['grasp_radial_scatter_mm']:6.1f}")
    print('\ngrasp error radial/tangential mm (* success)')
    for k in out['models']['E1']['positions']:
        print(k.ljust(13)+''.join((('*' if out['models'][m]['positions'][k]['success'] else ' ')+(f"{out['models'][m]['positions'][k]['grasp']['radial_mm']:+.0f}/{out['models'][m]['positions'][k]['grasp']['tangential_mm']:+.0f}" if out['models'][m]['positions'][k]['grasp'] else '-')).rjust(10) for m in out['models']))
    conds=list(out['models']['E1']['positions'])
    print('\nsigned j1_min error deg (* success)\n'+'cond'.ljust(13)+'need'.rjust(6)+''.join(m[:8].rjust(9) for m in out['models']))
    for k in conds:
        print(k.ljust(13)+f"{out['models']['E1']['positions'][k]['need_deg']:6.1f}"+''.join((('*' if out['models'][m]['positions'][k]['success'] else ' ')+f"{out['models'][m]['positions'][k]['error_deg']:+.1f}").rjust(9) for m in out['models']))


if __name__=='__main__':main()
