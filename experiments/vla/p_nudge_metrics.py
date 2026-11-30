#!/usr/bin/env python3
"""P2-1: cube-nudge probe metrics.

tracking = (tangential grasp point of the nudged run - that of the same model's un-nudged run at the
same position, eval/V/<base>/<model>/<id>) / (cube shift). 1 = the gripper followed the cube completely, 0 = it went to where
the cube was before the slide. Grasp point = e_bias_analysis.grasp_point (attach, else first
finger contact, else lowest point of the approach). `visible` = the whole cube is inside the wrist
image (8 px margin) in the first frame after the slide ended (learned runs only; they keep rgb/).

    python3 experiments/vla/p_nudge_metrics.py --models D200_s42_ema D200_s43_ema D200_s44_ema modular_D200
"""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from e_bias_analysis import grasp_point
P=ROOT/'experiments/vla/artifacts/protocol_20261125'
VARIANTS=['nudge_e_p25','nudge_e_m25','nudge_l_p15','nudge_l_m15','nudge_d_p10','nudge_d_m10']


def visible(path,end_sim):
    f=path/'frames.csv'
    if not f.exists() or not (path/'rgb').exists():return None
    import cv2
    rows=[r for r in csv.DictReader(f.open()) if float(r['stamp'])>=end_sim]
    if not rows:return None
    bgr=cv2.imread(str(path/rows[0]['filename']));mask=(bgr[:,:,2]>90)&(bgr[:,:,2]>bgr[:,:,1]*1.6)&(bgr[:,:,2]>bgr[:,:,0]*1.6);y,x=np.nonzero(mask)
    return bool(len(x)>=64 and x.min()>=8 and x.max()<bgr.shape[1]-8 and y.min()>=8 and y.max()<bgr.shape[0]-8)


def main():
    a=argparse.ArgumentParser();a.add_argument('--models',nargs='+',required=True);a.add_argument('--variants',nargs='+',default=VARIANTS);a.add_argument('--base',default='k16_delay');a=a.parse_args()
    V={r['id']:r for r in json.loads((P/'V.json').read_text())['positions']};out={}
    for m in a.models:
        allrows=[]
        for v in a.variants:
            rows=[]
            for res in sorted((P/'eval/V'/v/m).glob('V??/result.json')):
                path=res.parent;d=json.loads(res.read_text());n=json.loads((path/'nudge.json').read_text());ev=d['evaluation'];events=ev.get('events',[]);rid=path.name
                src=P/'eval/V'/a.base/m/rid;_,tt,_=grasp_point(src,V[rid]['xy'],json.loads((src/'result.json').read_text())['evaluation']['events'])
                _,t,how=grasp_point(path,V[rid]['xy'],events);mm=n['tangential_mm']
                rows.append(dict(id=rid,variant=v,success=bool(ev['success']),attach=any(e['event']=='attach' for e in events),tracking=(t-tt)/mm,grasp_instant=how,
                                 reason=(d.get('execution') or {}).get('reason'),visible=visible(path,n['end_sim']) if n['end_sim'] else None,cancelled=n['cancelled']))
            if rows:
                tr=np.array([r['tracking'] for r in rows]);vis=[r['visible'] for r in rows if r['visible'] is not None]
                print(f"{m} {v}: n={len(rows)} success {sum(r['success'] for r in rows)} attach {sum(r['attach'] for r in rows)} tracking median {np.median(tr):+.2f} mean {tr.mean():+.2f} (min {tr.min():+.2f}, max {tr.max():+.2f})"+(f" visible {sum(vis)}/{len(vis)}" if vis else ''))
            allrows+=rows
        if allrows:
            tr=np.array([r['tracking'] for r in allrows]);print(f"{m} ALL: n={len(allrows)} success {sum(r['success'] for r in allrows)} tracking median {np.median(tr):+.2f} mean {tr.mean():+.2f}\n")
        out[m]=allrows
    (P/'eval/V/nudge_metrics.json').write_text(json.dumps(out,indent=1));print('saved',P/'eval/V/nudge_metrics.json')


if __name__=='__main__':main()
