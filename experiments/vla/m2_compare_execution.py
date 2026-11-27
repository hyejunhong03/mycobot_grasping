#!/usr/bin/env python3
"""Audit the fixed-checkpoint E0/E1 pair, using the same D5 geometry definitions."""
import argparse,csv,copy,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from m2_d5_analyze import ROOT,TEACHER,trace,tool,forward,load_episode,first_sustained,interp,stats,save,sha
from m2_execution_audit import episode as audit_episode
from vla.diagnostics import motion_details


def summarize(run,teacher,target):
 path=run/'rollout/S0_00';ep=load_episode(path,True);m=ep['meta'];t0=m['ready_sim'];end=m['execution']['active_end_sim'];commands=json.loads((path/'policy_commands.json').read_text());sent=[r for r in commands if 'execution' in r];j=np.load(path/'signals.npz')['joints']
 attach=next(e['sim_s']-teacher['meta']['ready_sim'] for e in teacher['events'] if e['event']=='attach');pre=teacher['t']<=attach;tree=cKDTree(teacher['fixed'][pre]);departure,_=tree.query(ep['fixed']);grasp_dist=np.linalg.norm(ep['tcp']-target,axis=1)
 close=first_sustained(ep['t'],ep['qg'][:,6]<.98,.2)
 close_dist=float(np.interp(close,ep['t'],ep['distance'])*1000) if close is not None else None
 motion=None
 if ep['t'][-1]>=70:
  motion=float(np.linalg.norm(interp(np.array([20.,70.]),ep['t'],ep['tcp'])[1]-interp(np.array([20.,70.]),ep['t'],ep['tcp'])[0])*1000)
 target_rows=[]
 for i,r in enumerate(sent):
  stamp=r['absolute_times'][1];goal=np.array(r['predicted_chunk'])[r['selected_indices'][1]]
  next_send=sent[i+1]['execution']['send_sim'] if i+1<len(sent) else end
  held=next_send>=stamp-1e-9 and end>=stamp-1e-9
  support=j[0,0]<=stamp<=j[-1,0]
  actual=interp(np.array([stamp]),j[:,0],j[:,3:10])[0] if support else None
  arm_error=float(np.max(abs(actual[:6]-goal[:6]))) if support else None;g_error=float(abs(actual[6]-goal[6])) if support else None
  row=dict(chunk=i,target_sim_s=stamp,next_send_or_stop_sim_s=next_send,held_until_target=held,arm_max_error_rad=arm_error,g_error=g_error,
           actual_support=support,reached_5mrad=bool(support and held and arm_error<=.005 and g_error<=.005),controller_succeeded=all(v and v['status']==4 and v['error_code']==0 for v in r['execution']['results']))
  target_rows.append(row)
 cfg=json.loads((run/'rollout/protocol.json').read_text())['execution_contract'];rejected=[]
 for i,r in enumerate(commands):
  if 'rejection' in r and 'current_qg' in r:
   detail=motion_details(np.array(r['predicted_chunk'])[r['selected_indices']],r['absolute_times'],r['current_qg'],r['header_start_sim'],r['current_velocity'],cfg);rejected.append(dict(chunk=i,reason=r['rejection'],time_s=r['header_start_sim']-t0,detail=detail))
 violations=[e for r in rejected for e in r['detail']['events']]
 audit=audit_episode(path,cfg);save(run/'execution_audit.json',audit)
 if m['execution']['execution_mode']=='complete_chunk':
  for r in sent:
   if 'completion_sim' in r:assert r['completion_sim']>=r['absolute_times'][-1]-1e-9
  for i,r in enumerate(sent[:-1]):assert sent[i+1]['execution']['send_sim']>=r['absolute_times'][-1]-1e-9
 result=dict(mode=m['execution']['execution_mode'],active_duration_s=end-t0,commands=len(commands),sent=len(sent),execution_reason=m['execution']['reason'],failure_stage=(m['execution'].get('failure') or {}).get('stage'),
  min_tcp_to_grasp_target_mm=float(grasp_dist.min()*1000),min_grasp_distance_t_s=float(ep['t'][grasp_dist.argmin()]),min_tcp_to_cube_mm=float(ep['distance'].min()*1000),
  first_teacher_path_departure_10mm_0_5s=first_sustained(ep['t'],departure>.010,.5),first_teacher_path_departure_10mm_instant_s=float(ep['t'][np.flatnonzero(departure>.010)[0]]) if (departure>.010).any() else None,
  tcp_net_motion_20_70_mm=motion,tcp_net_motion_20_70_available=motion is not None,gripper_close_t_s=close,tcp_to_cube_at_close_mm=close_dist,min_actual_gap_mm=float(ep['gap'].min()*1000),
  second_target=dict(total=len(sent),held_until_timestamp=sum(r['held_until_target'] for r in target_rows),actual_reached_5mrad=sum(r['reached_5mrad'] for r in target_rows),actual_reached_fraction_5mrad=sum(r['reached_5mrad'] for r in target_rows)/len(sent) if sent else None,controller_successes=sum(r['controller_succeeded'] for r in target_rows),
   sensitivity=[dict(arm_rad=tol,g_tolerance=.005,count=sum(r['held_until_target'] and r['actual_support'] and r['arm_max_error_rad']<=tol and r['g_error']<=.005 for r in target_rows)) for tol in (.001,.005,.01)]),
  velocity_violation_events=sum(e['kind']=='velocity' for e in violations),acceleration_violation_events=sum(e['kind']=='acceleration' for e in violations),rejected_commands=rejected,
  attach_count=sum(e['event']=='attach' for e in ep['events']),full_success=bool(m['success']),outcome=json.loads((path/'evaluation/outcome.json').read_text()),
  initial_qg=m['initial_qg'],tracking=ep['tracking'],dispatch_feedback_age_max_s=audit['dispatch_feedback_age_max_s'],source_observation_age_max_s=audit['source_observation_age_max_s'],raw_joint_gap_max_s=audit['raw_joint_gap_max_s'],cancel_verified=m['execution']['cancel_verified'],audit_passed=not audit['issues'])
 save(run/'second_target_details.json',target_rows);save(run/'metrics.json',result)
 cols=np.c_[ep['t'],ep['tcp']*1000,ep['distance']*1000,grasp_dist*1000,ep['gap']*1000,departure*1000,ep['qg']]
 np.savetxt(run/'comparison_timeseries.csv',cols,delimiter=',',header='t_s,tcp_x_mm,tcp_y_mm,tcp_z_mm,cube_distance_mm,grasp_target_distance_mm,gap_mm,teacher_path_distance_mm,q1,q2,q3,q4,q5,q6,g',comments='')
 return result,ep,grasp_dist,departure


def main():
 parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=ROOT/'experiments/vla/artifacts/m2_e0_e1_patch_20261117');args=parser.parse_args();root=args.root.resolve()
 teacher=load_episode(TEACHER);descend=next(r for r in trace if r['event']=='request' and r['phase']=='descend');q=descend['goal']['trajectory']['points'][-1]['positions'];target=forward(q,tool)[:3,3]
 protocols=[json.loads((root/k/'rollout/protocol.json').read_text()) for k in ('E0','E1')];a,b=copy.deepcopy(protocols[0]),copy.deepcopy(protocols[1]);a['config']['execution'].pop('mode');b['config']['execution'].pop('mode');assert a==b,'Additional protocol difference'
 clips=[json.loads((root/k/'rollout/clip_integrity.json').read_text()) for k in ('E0','E1')];assert all(c['before']==c['after'] and c['changed_tensors']==0 for c in clips);assert clips[0]['before']==clips[1]['before']
 for source in ['vla/models/act.py','vla/models/clip_encoder.py','vla/inference_worker.py','vla/contracts.py','configs/vla/m2.yaml']:
  assert (root/'E0/rollout/source_snapshot'/source).read_bytes()==(root/'E1/rollout/source_snapshot'/source).read_bytes()
 results={};data={}
 for label in ('E0','E1'):
  metric,ep,gd,dep=summarize(root/label,teacher,target);results[label]=metric;data[label]=(ep,gd,dep)
 initial=np.max(np.abs(np.array(results['E0']['initial_qg'])-results['E1']['initial_qg']));assert initial<.005
 report=dict(results=results,held_constant_audit=True,only_protocol_difference='config.execution.mode',checkpoint_sha256=protocols[0]['checkpoint_sha256'],initial_qg_max_abs_difference=float(initial),grasp_target_m=target,teacher_reference=str(TEACHER.relative_to(ROOT)),repetitions_per_condition=1,
  definitions=dict(second_target='Must retain goal until scheduled target time and reach all arm axes within 0.005 rad plus normalized g within 0.005 at that time; denominator is all submitted goals including final truncated goals.',motion_20_70='Actual dynamic pad-centre displacement between t=20 and t=70; unavailable if safety stop occurs earlier.',violations='Existing command-entry/internal finite-difference validator; all rejected violating commands remain unsent. Not a continuous physical acceleration certification.',departure='Fixed TCP nearest distance to pre-attach Teacher path >10mm for >=0.5s; diagnostic threshold.',grasp_target='Recorded Teacher descend joint goal transformed with Teacher close-width tool; cube-centre distance also reported.'),
  limitations=['One pair; no statistical reliability estimate.','E1 also changes observation/inference cadence and their wait after goal completion.','If E1 stops early, later stagnation metrics are unavailable; do not extrapolate terminal hold to 70s.'])
 save(root/'comparison.json',report)
 plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.25})
 fig,axs=plt.subplots(2,2,figsize=(12,9),layout='constrained')
 for label,(ep,gd,dep) in data.items():
  axs[0,0].plot(ep['t'],gd*1000,label=label);axs[0,1].plot(ep['t'],dep*1000,label=label);axs[1,0].plot(ep['t'],ep['gap']*1000,label=label);axs[1,1].plot(ep['tcp'][:,0]*1000,ep['tcp'][:,2]*1000,label=label)
 axs[0,0].set(title='Distance to Teacher grasp target',xlabel='Time since observation_ready (s)',ylabel='TCP distance (mm)');axs[0,1].set(title='Distance to Teacher pre-grasp path',xlabel='Time (s)',ylabel='Nearest path distance (mm)');axs[0,1].axhline(10,color='r',ls='--')
 axs[1,0].axhspan(19,26.5,color='green',alpha=.15,label='Attach gap band');axs[1,0].set(title='Actual gripper pad gap',xlabel='Time (s)',ylabel='Gap (mm)');axs[1,1].scatter(target[0]*1000,target[2]*1000,marker='x',c='red',label='Grasp target');axs[1,1].set(title='Actual TCP spatial path',xlabel='World X (mm)',ylabel='World Z (mm)')
 for ax in axs.ravel():ax.legend()
 fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)
 for label in ('E0','E1'):print(label,json.dumps(results[label],default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))


if __name__=='__main__':main()
