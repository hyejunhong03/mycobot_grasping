"""Read-only log diagnosis: initial prediction, approach evolution, and execution tracking.
Exact-position successful workspace Teachers replace the earlier fitted grasp reference.
Elapsed-time comparisons are descriptive, not proof of visual/state causality.
"""
import json,sys,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src/mycobot_280_gazebo'))
from mycobot_280_gazebo.kinematics import forward
A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_bias_onset_20261124'
MODELS=['E2','E3_dropout','E4_s42','E4_s43','E4_s44']
def read(p):return json.loads(p.read_text())
def interp(t,ts,q):
 if np.any(np.diff(ts)<0):raise ValueError('time reversal')
 if t<ts[0] or t>ts[-1]:raise ValueError('extrapolation forbidden')
 return np.array([np.interp(t,ts,q[:,j]) for j in range(q.shape[1])])
def tangent_delta(q,ref,xy):
 u=np.array(xy)/np.linalg.norm(xy);v=np.array([-u[1],u[0]])
 return float((forward(q)[:2,3]-forward(ref)[:2,3])@v*1000)
def load_teacher(p):
 m=read(p/'metadata.json');z=np.load(p/'signals.npz');j=z['joints'];arm=z['arm'];trace=[json.loads(l) for l in (p/'teacher_actions.jsonl').read_text().splitlines()]
 requests=[x for x in trace if x['event']=='request' and x['label']=='arm'];start=next(x['sim_s'] for x in requests if x['phase']=='approach')
 descend=next(x for x in requests if x['phase']=='descend');grasp=np.array(descend['goal']['trajectory']['points'][-1]['positions'])
 # Time origin = actual controller request, removing setup / gripper-open waits.
 attach=next(e['sim_s'] for e in read(p/'evaluation/outcome.json')['events'] if e['event']=='attach')
 return dict(j=j,arm=arm,start=start,grasp=grasp,attach=attach,initial=interp(start,j[:,1],j[:,3:9]),path=str(p.relative_to(ROOT)))
def main():
 teachers={tuple(p['xy']):load_teacher(A/'workspace_teacher_20261123/points'/p['id']) for p in read(A/'workspace_teacher_20261123/plan.json')['points'][:12]}
 out={'method':'Initial chunk targets compared to exact-position Teacher desired at approach request + prediction horizon. Later trajectories aligned by elapsed time; no phase/causal equivalence claimed. Terminal alignment uses Teacher grasp waypoint, not time minima or polynomial fit. FK is gripper_base, not true fingertip TCP.','models':{}}
 for model in MODELS:
  parent=A/('e4_combined_20261124' if model.startswith('E4') else 'e_series_20261123')/'evaluation/k16'/model;cases=[]
  for path in sorted(parent.iterdir()):
   if not (path/'result.json').exists():continue
   result=read(path/'result.json')
   if result['perturbation'] is not None:continue
   xy=result['object_xy'];teacher=teachers[tuple(xy)];commands=read(path/'policy_commands.json');first=commands[0];t0=first['t_obs'];chunk=np.array(first['predicted_chunk']);z=np.load(path/'signals.npz');j=z['joints'];meta=read(path/'metadata.json')
   initial={}
   for index in [0,15]:
    horizon=(index+1)*.1;desired=interp(teacher['start']+horizon,teacher['arm'][:,1],teacher['arm'][:,3:9]);q=chunk[index,:6]
    initial[f'h{index+1}']=dict(horizon_s=horizon,j1_error_deg=float(np.degrees(q[0]-desired[0])),tangential_error_mm=tangent_delta(q,desired,xy))
   events=result['evaluation'].get('events',[]);att=[e['sim_s'] for e in events if e['event']=='attach'];contacts=read(path/'contacts.json') if (path/'contacts.json').exists() else [];contacts=[c for c in contacts if c.get('states') and meta['ready_sim']<=c['stamp']<=meta['ready_sim']+15]
   if att:tend=att[0];at='first_attach'
   elif contacts:tend=min(c['stamp'] for c in contacts);at='first_contact'
   else:
    ix=np.flatnonzero((j[:,1]>=t0)&(j[:,1]<=t0+15))[::20];tend=float(j[min(ix,key=lambda i:forward(j[i,3:9])[2,3]),1]);at='lowest_in_approach'
   qend=interp(tend,j[:,1],j[:,3:9]);series=[]
   for cmd in commands:
    elapsed=cmd['t_obs']-t0
    if cmd['t_obs']>tend or elapsed>7:break
    desired=interp(teacher['start']+elapsed,teacher['arm'][:,1],teacher['arm'][:,3:9]);q=np.array(cmd['qg_observed'][:6]);track=None
    if cmd.get('completion_qg') and cmd.get('selected_indices') and cmd.get('completion_sim',1e99)<=tend:
     goal=np.array(cmd['predicted_chunk'])[cmd['selected_indices'][-1],:6];actual=np.array(cmd['completion_qg'][:6]);track=dict(j1_error_deg=float(np.degrees(actual[0]-goal[0])),arm_max_error_rad=float(np.max(abs(actual-goal))))
    series.append(dict(elapsed_s=elapsed,actual_j1_error_deg=float(np.degrees(q[0]-desired[0])),actual_tangential_error_mm=tangent_delta(q,desired,xy),tracking=track))
   cases.append(dict(condition=path.name,xy=xy,success=result['evaluation']['success'],teacher=teacher['path'],initial_state_max_diff_rad=float(np.max(abs(np.array(first['qg_observed'][:6])-teacher['initial']))),first_chunk=initial,approach=series,terminal=dict(at=at,elapsed_s=tend-t0,j1_error_deg=float(np.degrees(qend[0]-teacher['grasp'][0])),tangential_error_mm=tangent_delta(qend,teacher['grasp'],xy)),input_commands_sha256=hashlib.sha256((path/'policy_commands.json').read_bytes()).hexdigest()))
  assert len(cases)==12
  tracks=[s['tracking'] for c in cases for s in c['approach'] if s['tracking']]
  summary=dict(first_h1_j1_mean_deg=float(np.mean([c['first_chunk']['h1']['j1_error_deg'] for c in cases])),first_h16_j1_mean_deg=float(np.mean([c['first_chunk']['h16']['j1_error_deg'] for c in cases])),terminal_j1_mean_deg=float(np.mean([c['terminal']['j1_error_deg'] for c in cases])),terminal_tangential_mean_mm=float(np.mean([c['terminal']['tangential_error_mm'] for c in cases])),max_completed_chunk_tracking_rad=max(t['arm_max_error_rad'] for t in tracks),initial_state_max_diff_rad=max(c['initial_state_max_diff_rad'] for c in cases))
  out['models'][model]=dict(summary=summary,cases=cases);print(model,summary,flush=True)
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'analysis.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 plt.rcParams['font.family']='Noto Sans CJK JP';fig,axes=plt.subplots(1,2,figsize=(12,4))
 for model in MODELS:
  cases=out['models'][model]['cases'];s0=next(c for c in cases if c['condition']=='S0');ss=s0['approach'];axes[0].plot([s['elapsed_s'] for s in ss],[s['actual_j1_error_deg'] for s in ss],'.-',label=model)
  axes[1].plot([0,1],[out['models'][model]['summary']['first_h16_j1_mean_deg'],out['models'][model]['summary']['terminal_j1_mean_deg']],'.-',label=model)
 axes[0].set(title='S0: 같은 경과 시간의 Teacher 대비 j1 차이',xlabel='첫 관찰 이후 시간 (s)',ylabel='j1 차이 (°)');axes[1].set(title='12개 위치: 초기 예측과 파지 시점 오차',xticks=[0,1],xticklabels=['첫 청크 1.6초 목표','파지/접촉 시점'],ylabel='평균 j1 차이 (°)')
 for ax in axes:ax.axhline(0,c='gray',lw=.8);ax.grid(alpha=.2)
 axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'bias_onset.png',dpi=160)
if __name__=='__main__':main()
