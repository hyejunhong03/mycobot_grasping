#!/usr/bin/env python3
"""P0-4: metrics on a protocol set (V or T) for learned policies and the modular baseline.

Per model: success, pick+lift (attach and lift held >= 0.5 s), failure types, uniform-delay use,
and the grasp point relative to the Teacher's own grasp point at the same position
(artifacts/protocol_20261125/points/<source>), so the Teacher gives error 0:
tangential/radial bias (mean), scatter (SD) and the tangential response slope (aim azimuth
regressed on cube azimuth; 1 = follows the cube). Results are also split by distance from the
place position (near < 40 mm; fixed before T was evaluated, see P1_RESULTS.md).

    python3 experiments/vla/protocol_metrics.py --set T --variant k16_delay --models D200_s42_ema D200_s43_ema D200_s44_ema --modular modular_D200
"""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from e_bias_analysis import grasp_point
P=ROOT/'experiments/vla/artifacts/protocol_20261125';PLACE=(.05,.17);NEAR_M=.040


def episode(path,xy,source):
    d=json.loads((path/'result.json').read_text());ev=d['evaluation'];events=ev.get('events',[]);ex=d.get('execution',{})
    att=[e['sim_s'] for e in events if e['event']=='attach'];det=[e['sim_s'] for e in events if e['event']=='detach']
    row=dict(success=bool(ev['success']),pick=bool(att) and (ev.get('lift_hold_s') or 0)>=.5,reason=ex.get('reason'),attach=bool(att),detach=bool(det),
             near=math.hypot(xy[0]-PLACE[0],xy[1]-PLACE[1])<NEAR_M,xy=xy)
    if not row['success']:
        row['failure']=(row['reason'] or ('no_grasp' if not att else 'released_early' if det and (det[0]-att[0]<8 or not ev.get('place_ok')) else 'no_release' if not det else 'place_or_other'))
    dl=path/'delay_log.json';row['delays']=[x['delay_s'] for x in json.loads(dl.read_text())['delays']] if dl.exists() else []
    if att:
        r,t,_=grasp_point(path,xy,events);tp=P/'points'/source
        tr,tt,how=grasp_point(tp,xy,json.loads((tp/'result.json').read_text())['evaluation']['events']);assert how=='attach'
        row.update(radial_mm=r-tr,tangential_mm=t-tt)
    return row


def summary(rows):
    g=[r for r in rows if 'radial_mm' in r];out=dict(n=len(rows),success=sum(r['success'] for r in rows),pick=sum(r['pick'] for r in rows))
    for key,sel in [('near',[r for r in rows if r['near']]),('far',[r for r in rows if not r['near']])]:out[key]=f"{sum(r['success'] for r in sel)}/{len(sel)}"
    f={};
    for r in rows:
        if not r['success']:f[r['failure']]=f.get(r['failure'],0)+1
    out['failures']=f;out['delay_runs']=sum(bool(r['delays']) for r in rows);out['delays']=sorted(d for r in rows for d in r['delays'])
    if len(g)>=3:
        rad=np.array([r['radial_mm'] for r in g]);tan=np.array([r['tangential_mm'] for r in g]);xy=np.array([r['xy'] for r in g])
        cr=np.hypot(*xy.T)*1000;ca=np.degrees(np.arctan2(xy[:,1],xy[:,0]))
        out.update(grasp_n=len(g),err_median_mm=float(np.median(np.hypot(rad,tan))),err_max_mm=float(np.hypot(rad,tan).max()),
                   tan_bias_mm=float(tan.mean()),tan_sd_mm=float(tan.std()),rad_bias_mm=float(rad.mean()),rad_sd_mm=float(rad.std()),
                   tan_slope=float(np.polyfit(ca,ca+np.degrees(tan/cr),1)[0]),rad_slope=float(np.polyfit(cr,cr+rad,1)[0]))
    return out


def main():
    a=argparse.ArgumentParser();a.add_argument('--set',required=True,choices=['V','T']);a.add_argument('--variant',default='k16_delay')
    a.add_argument('--models',nargs='+',default=[]);a.add_argument('--modular',nargs='*',default=[]);a=a.parse_args()
    pos=json.loads((P/f'{a.set}.json').read_text())['positions'];result={}
    for name,base in [(m,P/'eval'/a.set/a.variant/m) for m in a.models]+[(m,P/'eval'/a.set/m) for m in a.modular]:
        rows=[]
        for r in pos:
            if not (base/r['id']/'result.json').exists():print('MISSING',name,r['id']);continue
            row=episode(base/r['id'],r['xy'],r['source']);row['id']=r['id'];rows.append(row)
        s=summary(rows);result[name]=dict(summary=s,rows=rows)
        print(f"{name}: success {s['success']}/{s['n']} pick {s['pick']} near {s['near']} far {s['far']} failures {s['failures']} delay runs {s['delay_runs']} {s['delays']}")
        if 'grasp_n' in s:print(f"    grasp vs Teacher (n={s['grasp_n']}): median {s['err_median_mm']:.1f} max {s['err_max_mm']:.1f} mm | tangential bias {s['tan_bias_mm']:+.1f} sd {s['tan_sd_mm']:.1f} slope {s['tan_slope']:.3f} | radial bias {s['rad_bias_mm']:+.1f} sd {s['rad_sd_mm']:.1f} slope {s['rad_slope']:.3f}")
        for r in rows:
            if not r['success']:print(f"    FAIL {r['id']} {r['xy']} near={r['near']} {r['failure']} grasp_err=({r.get('radial_mm',float('nan')):+.1f},{r.get('tangential_mm',float('nan')):+.1f})")
    learned=[result[m]['summary'] for m in a.models]
    if len(learned)>1:
        v=np.array([s['success']/s['n'] for s in learned]);print(f'learned mean success {100*v.mean():.1f}% (SD {100*v.std():.1f}) over {len(learned)} seeds')
    out=P/'eval'/a.set/f'metrics_{a.variant}.json';out.write_text(json.dumps(result,indent=1));print('saved',out)


if __name__=='__main__':main()
