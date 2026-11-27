#!/usr/bin/env python3
"""Linear probe: do the frozen CLIP features that ACT receives encode the cube position?

Uses the C cache (B1's 6 + 40 M3 episodes). For each episode take the first observation
(robot still at the observation pose, so image differences come from the cube only and,
for _01 episodes, the start offset). Ridge regression from global (512) or mean/flattened
patch features to cube xy, evaluated leave-one-position-out.

    python3 experiments/vla/probe_cube_xy.py
"""
import json,sys
from pathlib import Path
import numpy as np,torch
A=Path(__file__).resolve().parent/'artifacts';M3=A/'m3_expand_20261123'
p=torch.load(M3/'cache/C/features.pt',map_location='cpu',weights_only=True)
prog=json.loads((M3/'progress.json').read_text());xy={e['name']:e['xy'] for e in prog['episodes']}
xy.update({f'S{i}_{j:02d}':v for i,v in enumerate([[0.18,0],[0.175,0.01],[0.16,0.025]]) for j in range(2)})
ids=np.array(p['episode_ids']);steps=np.array(p['step_ids'])
first=[np.flatnonzero((ids==e))[0] for e in dict.fromkeys(ids)]
E=ids[first];Y=np.array([xy[e] for e in E])*1000;pos=np.array([f'{a:.0f},{b:.0f}' for a,b in Y])
feats=dict(global_=p['global_features'][first].numpy(),patch_mean=p['patch_features'][first].mean(1).numpy(),patch_flat=p['patch_features'][first].reshape(len(first),-1).numpy())
def ridge(X,y,lam):
    mu=X.mean(0);Xc=X-mu;ym=y.mean(0)
    K=Xc@Xc.T;a=np.linalg.solve(K+lam*np.eye(len(K)),y-ym);return lambda Z:(Z-mu)@(Xc.T@a)+ym
print(f'{len(E)} episodes, {len(set(pos))} positions; baseline (predict mean) MAE {np.abs(Y-Y.mean(0)).mean(0).round(1)} mm')
for name,X in feats.items():
    for lam in [1e-3,1e-1,10]:
        err=[]
        for g in sorted(set(pos)):
            tr=pos!=g;f=ridge(X[tr],Y[tr],lam);err.append(np.abs(f(X[~tr])-Y[~tr]))
        e=np.concatenate(err);print(f'{name:11s} lam={lam:<6g} leave-one-position-out MAE x={e[:,0].mean():.1f} y={e[:,1].mean():.1f} mm')
