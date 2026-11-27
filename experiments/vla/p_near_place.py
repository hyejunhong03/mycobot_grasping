#!/usr/bin/env python3
"""Probe set N: cube positions on rings around the place position (0.05, 0.17).

Question: do the post-grasp failures (early release, hover, drop) depend on the distance between
the pick position and the place position? Diagnostic only: not V, not T, never used for selection.
Rings at 10..70 mm, 3 points per ring, inside the protocol region with a margin (r 0.155-0.223 m,
azimuth <= 78 deg, x >= 0.045 m: the D collection lost visibility for x < 0.045), >= 10 mm from every
T position (T is not evaluated or inspected). Distance to D200 training positions is NOT restricted
(D covers the region at ~12 mm spacing); it is recorded per point as train_mm.

    python3 experiments/vla/p_near_place.py         # writes artifacts/protocol_20261125/N.json
"""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(Path(__file__).resolve().parent))
from p_protocol import in_region,save,OUT
PLACE=np.array([.05,.17]);RINGS_MM=[10,20,30,40,55,70];PER_RING=3


def main():
    A=ROOT/'experiments/vla/artifacts'
    d=sorted(json.loads((A/'d_collect_20261125/progress.json').read_text())['episodes'],key=lambda e:e['order'])[:200]
    D=np.array([e['xy'] for e in d])
    T=np.array([r['xy'] for r in json.loads((OUT/'T.json').read_text())['positions']])
    far=lambda p,S,m:np.hypot(*(S-p).T).min()>=m
    rows=[]
    for ring in RINGS_MM:
        cand=[]
        for deg in range(0,360,5):
            p=PLACE+ring/1000*np.array([math.cos(math.radians(deg)),math.sin(math.radians(deg))])
            r=math.hypot(*p);az=math.degrees(math.atan2(p[1],p[0]))
            if in_region(*p) and .155<=r<=.223 and az<=78 and p[0]>=.045 and far(p,T,.010):cand.append((deg,p))
        # greedy farthest-point choice in angle so the ring is covered as evenly as the region allows
        chosen=[cand[0]]
        while len(chosen)<min(PER_RING,len(cand)):
            chosen.append(max([c for c in cand if c not in chosen],key=lambda c:min(min(abs(c[0]-o[0]),360-abs(c[0]-o[0])) for o in chosen)))
        for deg,p in sorted(chosen,key=lambda c:c[0]):
            rows.append(dict(id=f'N{len(rows):02d}',source=f'ring{ring}mm_{deg}deg',xy=[round(float(p[0]),4),round(float(p[1]),4)],ring_mm=ring,train_mm=round(float(np.hypot(*(D-p).T).min())*1000,1)))
    out=dict(use='diagnostic probe around the place position; not for model selection',place_xy=PLACE.tolist(),positions=rows)
    out['sha256']=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest();save(OUT/'N.json',out)
    for r in rows:print(r['id'],r['xy'],r['source'],'r=%.3f az=%.1f'%(math.hypot(*r['xy']),math.degrees(math.atan2(r['xy'][1],r['xy'][0]))))


if __name__=='__main__':main()
