#!/usr/bin/env python3
"""Audit diagnostic inputs, summarize camera/range traces, and render evidence."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src/mycobot_280_gazebo'))
import numpy as np
from m2_diagnostic_common import read,save
from vla.probe import sha256
from mycobot_280_gazebo.kinematics import forward
A=ROOT/'experiments/vla/artifacts';OUT=A/'m2_diagnostics_20261117'

def main():
    checks=[]
    for name in ('m2_global_matched','m2_patch_matched','m2_rollout_global_matched','m2_rollout_patch_matched'):
        root=A/name;manifest=read(root/'file_sha256.json');bad=[p for p,h in manifest.items() if sha256(root/p)!=h];checks.append(dict(dataset=name,files=len(manifest),mismatches=bad))
    episodes={'S0_00','S0_01','S1_00','S1_01','S2_00','S2_01'};bad=[];count=0;input_hashes={}
    for row in csv.DictReader((A/'m1_z20/manifest.csv').open()):
        if row['episode_id'] not in episodes:continue
        path=A/'m1_z20'/row['path']
        for name,key in [('steps.npz','steps_sha256'),('signals.npz','signals_sha256'),('metadata.json','metadata_sha256'),('raw/raw_0.db3','raw_bag_sha256')]:
            h=sha256(path/name);count+=1;input_hashes[str((path/name).relative_to(ROOT))]=h
            if h!=row[key]:bad.append(str(path/name))
        input_hashes[str((path/'teacher_actions.jsonl').relative_to(ROOT))]=sha256(path/'teacher_actions.jsonl')
    checks.append(dict(dataset='M1 six source episodes',files=count,mismatches=bad))
    assert not any(c['mismatches'] for c in checks);save(OUT/'source_integrity.json',dict(checks=checks,input_hashes=input_hashes,passed=True))
    workspace={};cfg=read(A/'m2_rollout_global_matched/protocol.json')['config']['rollout']
    for mode in ('global','patch'):
        import torch
        d=torch.load(A/'m2_cache/features.pt',weights_only=True);p=np.load(OUT/f'd4_{mode}_predictions.npz')['z0'];target=d['physical_action'].numpy();mask=d['mask'].numpy();workspace[mode]={}
        # Full valid horizons include every eligible selected point in every latency condition.
        for label,actions in [('teacher',target),('policy',p)]:
            xyz=np.array([forward(q[:6])[:3,3] for q in actions[mask]])
            workspace[mode][label]=dict(points=len(xyz),outside=int(((xyz<cfg['workspace_min_m'])|(xyz>cfg['workspace_max_m'])).any(1).sum()),min_xyz=xyz.min(0),max_xyz=xyz.max(0))
    save(OUT/'d1_workspace.json',workspace)
    summaries=[]
    for path in sorted((OUT/'d3_live').glob('[0-9][0-9]_*')):
        if not path.is_dir():continue
        row=read(path/'diagnostic_result.json');a=np.load(path/'camera_age_probes.npy');a=a[(a[:,0]>=row['ready'])&(a[:,0]<=row['end'])];stale=a[a[:,4]>.1];groups=[]
        for t in stale:
            if not groups or t[0]-groups[-1][-1][0]>.03:groups.append([])
            groups[-1].append(t)
        intervals=[dict(first_sim=float(g[0][0]),last_sim=float(g[-1][0]),probes=len(g),max_age_s=float(max(t[4] for t in g))) for g in groups]
        frames=list(csv.DictReader((path/'frames.csv').open()));max_t=a[np.argmax(a[:,4]),0];near=[f for f in frames if max_t-.4<float(f['received_sim'])<max_t+.4]
        joint=np.load(path/'signals.npz')['joints'];joint=joint[joint[:,1]>=row['ready']];commands=read(path/'diagnostic_commands.json')
        summary=dict(**row,stale_intervals=intervals,frames_near_max_age=near,including_terminal_hold_gripper_min=float(joint[:,9].min()),including_terminal_hold_gripper_max=float(joint[:,9].max()),last_transaction=commands[-1]['execution'] if commands else None)
        save(path/'camera_diagnostic.json',summary);summaries.append(summary)
    save(OUT/'d3_summary.json',summaries)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,1,figsize=(10,7),constrained_layout=True)
    for n,label in [('02_recorded_gripper','Gripper only'),('04_recorded_arm_and_gripper','Arm + gripper (cancel at first fault)')]:
        path=OUT/'d3_live'/n;row=read(path/'diagnostic_result.json');j=np.load(path/'signals.npz')['joints'];j=j[(j[:,1]>=row['ready'])&(j[:,1]<=row['end'])];axs[0].plot(j[:,0]-row['ready'],j[:,9],label=label,lw=1)
    axs[0].axhline(1.0001,color='r',ls='--',label='Measured upper limit');axs[0].set(xlabel='Time since ready (simulation s)',ylabel='Measured gripper fraction',title='Policy-free replay of the same saved gripper commands');axs[0].legend(fontsize=8)
    path=OUT/'d3_live/00_idle_camera';row=read(path/'diagnostic_result.json');age=np.load(path/'camera_age_probes.npy');age=age[(age[:,0]>=row['ready'])&(age[:,0]<=row['end'])];axs[1].plot(age[:,0]-row['ready'],age[:,4]*1000,lw=.7);axs[1].axhline(100,color='r',ls='--',label='Existing 100 ms threshold');axs[1].set(xlabel='Time since ready (simulation s)',ylabel='Latest RGB frame age (ms)',title='Idle camera: no policy, no motion, no artificial delay');axs[1].legend(fontsize=8)
    fig.savefig(OUT/'d3_traces.png',dpi=160);plt.close(fig)
    print(json.dumps(checks));print('workspace',workspace)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT)
    OUT=parser.parse_args().output.resolve();main()
