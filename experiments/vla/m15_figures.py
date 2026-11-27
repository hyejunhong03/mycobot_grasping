#!/usr/bin/env python3
"""Render saved M1.5 measurements only; never fit or select a model."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(data,out):
    records=json.loads((out/'test_predictions.json').read_text())
    truth=np.array([r['truth'] for r in records])
    pred={name:np.array([r[name+'_prediction'] for r in records]) for name in ('global','patch')}
    all_points=np.concatenate([truth,*pred.values()]);lo=all_points.min(axis=0)-8;hi=all_points.max(axis=0)+8
    report=json.loads((out/'report.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,5),sharex=True,sharey=True)
    for ax,name in zip(axes,('global','patch')):
        p=pred[name];ax.scatter(*truth.T,s=13,c='black',label='GT')
        ax.quiver(*truth.T,*(p-truth).T,angles='xy',scale_units='xy',scale=1,color='tab:red',width=.003)
        ax.set(xlim=(lo[0],hi[0]),ylim=(hi[1],lo[1]),xlabel='u (original image px)',ylabel='v (original image px)',
               title=f'{name}: MAE {report["metrics"][name]["pixel_mae"]:.2f}px')
        ax.set_aspect('equal');ax.grid(alpha=.25)
    fig.suptitle('Held-out positions: arrows from target centre to prediction (same axes)')
    fig.tight_layout();fig.savefig(out/'heldout_errors_full.png',dpi=170);plt.close(fig)
    positions=json.loads((data/'positions_and_splits.json').read_text())
    fig,ax=plt.subplots(figsize=(6,5))
    for split,colour in [('train','tab:blue'),('validation','tab:orange'),('test','tab:red')]:
        xy=np.array([p['xy'] for p in positions if p['split']==split])*1000
        ax.scatter(*xy.T,label=f'{split} ({len(xy)} positions)',c=colour,s=50)
    ax.set(xlabel='world x (mm)',ylabel='world y (mm)',title='Position split; each 2x2 block stays in one split')
    ax.legend();ax.grid(alpha=.2);ax.set_aspect('equal');fig.tight_layout();fig.savefig(out/'position_splits.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();render(a.data,a.output)
