#!/usr/bin/env python3
"""Read-only D5 analysis of the headless Patch run; no model execution or training."""
import csv,hashlib,json,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/mycobot_280_gazebo'))
from mycobot_280_gazebo.kinematics import forward,transform
from mycobot_280_gazebo.gripper_gap import pad_vertices,gap_at
A=ROOT/'experiments/vla/artifacts'
PATCH=A/'m2_patch_observer_headless_20261117_01/rollout/S0_00'
TEACHER=A/'m1_z20/episodes/S0_00'
CONTROL=A/'m2_execution_fix/teacher_isolated/S0_00'
OUT=A/'m2_d5_patch_headless_20261117'

def read(p):return json.loads(p.read_text())
def save(p,d):p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def interp(t,ts,x):return np.column_stack([np.interp(t,ts,x[:,i]) for i in range(x.shape[1])])
def stats(x):return dict(min=float(np.min(x)),median=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(np.max(x)))
def first_sustained(t,condition,seconds=.5):
 n=max(1,round(seconds/np.median(np.diff(t))))
 hits=np.convolve(np.asarray(condition,int),np.ones(n,int),'valid')
 ii=np.where(hits==n)[0]
 return float(t[ii[0]]) if len(ii) else None

pads=pad_vertices()
trace=[json.loads(l) for l in (TEACHER/'teacher_actions.jsonl').read_text().splitlines()]
close_request=next(r for r in trace if r['event']=='request' and r['phase']=='close')
closed_drive=close_request['goal']['trajectory']['points'][0]['positions'][0]
closed_gap,tool=gap_at(pads,closed_drive)

def geometry(qg):
 # Dynamic pad midpoint follows the same measured drive geometry as grasp_attach.
 gaps=[];tcp=[];fixed=[];base=[];down=[]
 for q in qg:
  gap,centre=gap_at(pads,-.74+.89*q[6]);pose=forward(q[:6]);gaps.append(gap)
  tcp.append(pose[:3,:3]@centre+pose[:3,3]);fixed.append(pose[:3,:3]@tool+pose[:3,3]);base.append(pose[:3,3])
  down.append(np.degrees(np.arccos(np.clip(np.dot(pose[:3,1],[0,0,-1]),-1,1))))
 return dict(gap=np.array(gaps),tcp=np.array(tcp),fixed=np.array(fixed),base=np.array(base),down=np.array(down))

def load_episode(path,policy=False):
 meta=read(path/'metadata.json');signals=np.load(path/'signals.npz');j=signals['joints'];t0=meta['ready_sim']
 duration=(meta['execution']['active_end_sim'] if policy else meta['end_sim'])-t0
 t=np.arange(0,duration,.01);absolute=t0+t
 assert np.all(np.diff(j[:,0])>0)
 qg=interp(absolute,j[:,0],j[:,3:10]);g=geometry(qg);obj=np.load(path/'evaluation/object.npy')
 assert absolute[0]>=obj[0,0] and absolute[-1]<=obj[-1,0]
 cube=interp(absolute,obj[:,0],obj[:,1:4]);distance=np.linalg.norm(g['tcp']-cube,axis=1)
 gr=signals['gripper'];arm=signals['arm'];ref_g=(np.interp(absolute,gr[:,0],gr[:,3])+.74)/.89
 ref_gap=np.array([gap_at(pads,-.74+.89*v)[0] for v in ref_g])
 tracking={}
 for key,rows in [('arm',arm),('gripper',gr)]:
  rows=rows[(rows[:,0]>=t0)&(rows[:,0]<=t0+duration)];err=np.abs(rows[:,3:9]-rows[:,9:15])
  tracking[key]=dict(mae_each_rad=err.mean(0),max_each_rad=err.max(0),all_rad=stats(err.ravel()))
 mimic=gr[:,9:15]-gr[:,9:10]*np.array([1,1,-1,-1,-1,1])
 return dict(path=path,meta=meta,t=t,qg=qg,cube=cube,distance=distance,ref_g=ref_g,ref_gap=ref_gap,tracking=tracking,mimic_max_rad=float(np.abs(mimic).max()),events=read(path/'evaluation/attach_events.json'),**g)

def validate_fk(urdf,qg):
 robot=ET.parse(urdf).getroot();parents={j.find('child').get('link'):j for j in robot.findall('joint')};chain=[];link='gripper_base'
 while link in parents:
  j=parents[link];chain.append(j);link=j.find('parent').get('link')
 errors=[];names=['joint2_to_joint1','joint3_to_joint2','joint4_to_joint3','joint5_to_joint4','joint6_to_joint5','joint6output_to_joint6']
 for q in qg[::max(1,len(qg)//20)]:
  values=dict(zip(names,q[:6]));mat=np.eye(4)
  for j in reversed(chain):
   origin=j.find('origin');xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else [0,0,0];rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else [0,0,0];mat=mat@transform(xyz,*rpy)
   if j.get('type') in ('continuous','revolute'):
    axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');assert np.allclose(axis,[0,0,1]);mat=mat@transform([0,0,0],0,0,values[j.get('name')])
  errors.append(float(np.abs(mat-forward(q[:6])).max()))
 assert max(errors)<1e-8,errors
 return max(errors)

def window_metrics(ep,a,b):
 mask=(ep['t']>=a)&(ep['t']<b);t=ep['t'][mask];pos=ep['tcp'][mask];d=ep['distance'][mask];q=ep['qg'][mask]
 return dict(start_s=a,end_s=b,samples=len(t),distance_mm=stats(d*1000),start_distance_mm=d[0]*1000,end_distance_mm=d[-1]*1000,
  closest_t_s=t[np.argmin(d)],tcp_start_mm=pos[0]*1000,tcp_end_mm=pos[-1]*1000,tcp_axis_span_mm=np.ptp(pos,axis=0)*1000,
  tcp_net_motion_mm=np.linalg.norm(pos[-1]-pos[0])*1000,tcp_path_100hz_mm=np.linalg.norm(np.diff(pos,axis=0),axis=1).sum()*1000,
  tcp_max_displacement_from_start_mm=np.linalg.norm(pos-pos[0],axis=1).max()*1000,arm_joint_span_rad=np.ptp(q[:,:6],axis=0),
  gripper_g=stats(q[:,6]),gap_mm=stats(ep['gap'][mask]*1000),down_angle_deg=stats(ep['down'][mask]))

def main():
 OUT.mkdir(exist_ok=False);patch=load_episode(PATCH,True);teacher=load_episode(TEACHER);control=load_episode(CONTROL)
 fk_error=validate_fk(PATCH.parent/'robot.urdf',patch['qg'])
 phases=[]
 for r in trace:
  if r['event']=='request':phases.append(dict(phase=r['phase'],controller=r['label'],t_s=r['sim_s']-teacher['meta']['ready_sim']))
 windows=[window_metrics(patch,a,b) for a,b in [(0,10),(10,20),(20,70)]]
 commands=read(PATCH/'policy_commands.json');sent=[r for r in commands if 'execution' in r];assert len(sent)==len(commands)
 pred=np.array([r['predicted_chunk'] for r in sent]);current=np.array([r['current_qg'] for r in sent]);observed=np.array([r['qg_observed'] for r in sent]);indices=np.array([r['selected_indices'] for r in sent]);ct=np.array([r['header_start_sim']-patch['meta']['ready_sim'] for r in sent]);assert np.all(indices==[1,2])
 arm_delta=np.linalg.norm(pred[:,:,:6]-current[:,None,:6],axis=2);grip_delta=np.abs(pred[:,:,6]-current[:,None,6]);physical_delta=np.sqrt(arm_delta**2+(.89*grip_delta)**2)
 observed_delta=np.linalg.norm(pred[:,:,:6]-observed[:,None,:6],axis=2)
 pred_geom=geometry(pred.reshape(-1,7));pred_tcp=pred_geom['tcp'].reshape(-1,16,3);pred_gap=pred_geom['gap'].reshape(-1,16)
 cube_at_commands=interp(ct,patch['t'],patch['cube']);pred_dist=np.linalg.norm(pred_tcp-cube_at_commands[:,None,:],axis=2)
 nowgeom=geometry(current);pred_tcp_delta=np.linalg.norm(pred_tcp-nowgeom['tcp'][:,None,:],axis=2)
 accept=np.array([max(r['execution']['accept_sim']) for r in sent[1:]]);headers=np.array([r['header_start_sim'] for r in sent[1:]]);first=np.array([r['absolute_times'][0] for r in sent[:-1]]);second=np.array([r['absolute_times'][1] for r in sent[:-1]])
 revisions=dict(pairs=len(accept),next_header_before_first=int((headers<first).sum()),next_accept_before_first=int((accept<first).sum()),next_accept_before_second=int((accept<second).sum()),next_accept_minus_first_s=stats(accept-first),next_accept_minus_second_s=stats(accept-second))
 action_windows=[]
 for a,b in [(0,10),(10,20),(20,70)]:
  mask=(ct>=a)&(ct<b);row=dict(start_s=a,end_s=b,chunks=int(mask.sum()),horizons={})
  for k in [0,1,2,7,15]:row['horizons'][str(k)]=dict(arm_delta_rad=stats(arm_delta[mask,k]),physical_7d_delta_rad=stats(physical_delta[mask,k]),gripper_g_delta=stats(grip_delta[mask,k]),observed_arm_delta_rad=stats(observed_delta[mask,k]),tcp_delta_mm=stats(pred_tcp_delta[mask,k]*1000),cube_distance_mm=stats(pred_dist[mask,k]*1000),predicted_gap_mm=stats(pred_gap[mask,k]*1000))
  row['first_selected_arm_delta_below_1mrad_fraction']=float(np.mean(arm_delta[mask,1]<.001));row['all_horizons_closest_cube_distance_mm']=stats(pred_dist[mask].min(1)*1000);row['all_horizons_min_gap_mm']=stats(pred_gap[mask].min(1)*1000);action_windows.append(row)
 # Geometry-only trajectory comparison removes the Teacher's initial hold and timing differences.
 attach=next(e['sim_s']-teacher['meta']['ready_sim'] for e in teacher['events'] if e['event']=='attach');pre=teacher['t']<=attach;tt=teacher['t'][pre];tp=teacher['fixed'][pre]
 tree=cKDTree(tp);near,idx=tree.query(patch['fixed']);spatial={str(mm):first_sustained(patch['t'],near>mm/1000,.5) for mm in [5,10,20]}
 nearest_path=dict(reference='Teacher actual fixed-TCP path from observation_ready until first attach',distance_mm=stats(near*1000),first_over_threshold_for_0_5s=spatial)
 div=spatial['10'];di=int(np.searchsorted(patch['t'],div)) if div is not None else 0
 nearest_path['first_10mm_divergence']=dict(policy_t_s=div,nearest_teacher_t_s=tt[idx[di]],policy_tcp_mm=patch['fixed'][di]*1000,nearest_teacher_tcp_mm=tp[idx[di]]*1000,policy_g=patch['qg'][di,6],nearest_teacher_g=teacher['qg'][pre][idx[di],6])
 grasp={}
 for name,ep in [('patch',patch),('teacher',teacher),('same_executor_teacher',control)]:
  reach=ep['distance']<=.020;band=(ep['gap']>=.019)&(ep['gap']<=.0265);t=ep['t'];firstclose=first_sustained(t,ep['qg'][:,6]<.98,.2)
  at=int(np.searchsorted(t,firstclose)) if firstclose is not None else 0
  grasp[name]=dict(first_g_below_0_98_for_0_2s=firstclose,distance_at_close_onset_mm=ep['distance'][at]*1000,min_distance_mm=float(ep['distance'].min()*1000),min_distance_t_s=float(t[ep['distance'].argmin()]),min_gap_mm=float(ep['gap'].min()*1000),min_g=float(ep['qg'][:,6].min()),samples_within_20mm=int(reach.sum()),samples_with_gap_in_19_to_26_5mm=int(band.sum()),samples_satisfying_both=int((reach&band).sum()),events=[dict(**e,t_s=e['sim_s']-ep['meta']['ready_sim']) for e in ep['events']],tracking=ep['tracking'],mimic_max_rad=ep['mimic_max_rad'])
 report=dict(policy_path=str(PATCH.relative_to(ROOT)),teacher_path=str(TEACHER.relative_to(ROOT)),control_teacher_path=str(CONTROL.relative_to(ROOT)),time_origin='each episode observation_ready / ready_sim; no rollout-time input to policy',sample_dt_s=.01,
  tcp_definition='actual pad midpoint from measured drive and FK; fixed tool uses recorded Teacher close gap for path comparison',fixed_tool_m=tool,teacher_requested_closed_drive_rad=closed_drive,teacher_requested_closed_gap_mm=closed_gap*1000,fk_vs_saved_urdf_max_element_error=fk_error,
  d5_1=windows,d5_2=action_windows,goal_replacements=revisions,d5_3=grasp,d5_4=nearest_path,teacher_phases=phases,execution=patch['meta']['execution'],outcome=read(PATCH/'evaluation/outcome.json'),
  limitations=['No retraining or policy rerun; association and necessary-condition failures, not a causal intervention on scheduling.', 'No proof that K=2 completion or temporal aggregation alone restores grasp; entire late horizons remain away from cube.', 'Gripper geometry assumes coupled fingertips; coupling residual is reported. Position is reconstructed FK, checked against saved URDF; not a new TF measurement.', '5/10/20 mm spatial-departure and 1 mrad hold thresholds are diagnostic choices, not validated grasp thresholds. Attach distance/gap criteria come from existing simulator.', 'No extrapolation of the shorter Teacher to 70 seconds. All 7D norms convert normalized g to drive radians; arm-only and g are also separate.'])
 save(OUT/'results.json',report)
 for name,ep in [('patch',patch),('teacher',teacher),('teacher_same_executor',control)]:
  cols=np.c_[ep['t'],ep['qg'],ep['tcp']*1000,ep['fixed']*1000,ep['cube']*1000,ep['distance']*1000,ep['gap']*1000,ep['ref_g'],ep['ref_gap']*1000]
  np.savetxt(OUT/(name+'_timeseries.csv'),cols,delimiter=',',header='t_s,q1,q2,q3,q4,q5,q6,g,tcp_x_mm,tcp_y_mm,tcp_z_mm,fixed_x_mm,fixed_y_mm,fixed_z_mm,cube_x_mm,cube_y_mm,cube_z_mm,distance_mm,gap_mm,desired_g,desired_gap_mm',comments='')
 with (OUT/'action_deltas.csv').open('w') as f:
  writer=csv.writer(f);writer.writerow(['chunk','t_s','horizon_index','selected','arm_delta_rad','physical_7d_delta_rad','gripper_g_delta','tcp_delta_mm','predicted_cube_distance_mm','predicted_gap_mm'])
  for n in range(len(sent)):
   for k in range(16):writer.writerow([n,ct[n],k,k in indices[n],arm_delta[n,k],physical_delta[n,k],grip_delta[n,k],pred_tcp_delta[n,k]*1000,pred_dist[n,k]*1000,pred_gap[n,k]*1000])
 np.savez_compressed(OUT/'derived.npz',policy_t=patch['t'],teacher_t=teacher['t'],policy_tcp=patch['tcp'],teacher_tcp=teacher['tcp'],policy_fixed_tcp=patch['fixed'],teacher_fixed_tcp=teacher['fixed'],command_t=ct,arm_delta=arm_delta,physical_delta=physical_delta,gripper_delta=grip_delta,pred_tcp=pred_tcp,pred_gap=pred_gap,nearest_teacher_path_distance=near,nearest_teacher_t=tt[idx])
 plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.25})
 fig,axs=plt.subplots(3,1,figsize=(11,10),layout='constrained')
 axs[0].plot(patch['t'],patch['distance']*1000,label='Patch');axs[0].plot(teacher['t'],teacher['distance']*1000,label='Teacher');axs[0].axhline(20,color='r',ls='--',label='Attach reach: 20 mm');axs[0].set(ylabel='Pad centre to cube (mm)',title='D5-1: Approach, retreat, then a distant plateau');axs[0].legend()
 for k,l in enumerate('XYZ'):axs[1].plot(patch['t'],patch['tcp'][:,k]*1000,label='TCP '+l)
 axs[1].plot(patch['t'],patch['cube'][:,2]*1000,'k--',label='Cube Z');axs[1].set(ylabel='World position (mm)');axs[1].legend(ncol=4)
 for k in range(6):axs[2].plot(patch['t'],patch['qg'][:,k],label=f'q{k+1}')
 axs[2].set(xlabel='Seconds from observation_ready',ylabel='Actual arm angle (rad)');axs[2].legend(ncol=6)
 for ax in axs:
  for t in (10,20):ax.axvline(t,color='gray',ls=':')
 fig.savefig(OUT/'d5_1_motion.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(3,1,figsize=(11,10),layout='constrained')
 for k,l in [(0,'h=0 (not selected)'),(1,'h=1 (first selected)'),(2,'h=2 (second selected)'),(15,'h=15')]:axs[0].semilogy(ct,np.maximum(arm_delta[:,k],1e-8),label=l)
 axs[0].axhline(.001,color='gray',ls=':');axs[0].set(ylabel='Arm target - actual L2 (rad)',title='D5-2: The first selected target becomes nearly current state');axs[0].legend(ncol=2)
 late=(ct>=20)&(ct<70);med=np.median(arm_delta[late],axis=0);lo,hi=np.percentile(arm_delta[late],[5,95],axis=0);axs[1].plot(np.arange(16),med,'o-');axs[1].fill_between(np.arange(16),lo,hi,alpha=.2);axs[1].axvspan(.8,1.2,color='orange',alpha=.25);axs[1].set(xlabel='Original horizon index (0-based)',ylabel='Arm delta (rad)',title='20-70 s: median and 5-95 percentile; selected indices are 1, 2')
 axs[2].plot(ct[:-1],(accept-first)*1000,label='Next acceptance - first target');axs[2].plot(ct[:-1],(accept-second)*1000,label='Next acceptance - second target');axs[2].axhline(0,color='k',ls='--');axs[2].set(xlabel='Seconds from observation_ready',ylabel='Timing difference (ms)');axs[2].legend()
 fig.savefig(OUT/'d5_2_actions.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(3,1,figsize=(11,10),layout='constrained')
 for name,ep,col in [('Patch',patch,'tab:blue'),('Teacher',teacher,'tab:orange')]:
  axs[0].plot(ep['t'],ep['ref_g'],ls='--',color=col,label=name+' desired');axs[0].plot(ep['t'],ep['qg'][:,6],color=col,label=name+' actual')
  axs[1].plot(ep['t'],ep['gap']*1000,color=col,label=name+' actual gap')
  axs[2].plot(ep['t'],ep['distance']*1000,color=col,label=name)
  for e in ep['events']:
   for ax in axs:ax.axvline(e['sim_s']-ep['meta']['ready_sim'],color=col,ls=':',alpha=.65)
 axs[0].set(ylabel='Normalized gripper g (1=open)',title='D5-3: Premature partial closing, no reach, no attach');axs[0].legend(ncol=2)
 axs[1].axhspan(19,26.5,color='green',alpha=.15,label='Attach gap band');axs[1].axhline(27,color='red',ls=':',label='Release gap');axs[1].set(ylabel='Pad gap (mm)');axs[1].legend(ncol=3)
 axs[2].axhline(20,color='r',ls='--');axs[2].set(xlabel='Seconds from observation_ready',ylabel='Pad centre to cube (mm)');axs[2].legend()
 fig.savefig(OUT/'d5_3_gripper.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(12,9),layout='constrained')
 for ax,ij in zip(axs[0],[(0,1),(0,2)]):
  ax.plot(tp[:,ij[0]]*1000,tp[:,ij[1]]*1000,label='Teacher before attach',lw=2)
  sel=patch['t']<=10;ax.plot(patch['fixed'][sel,ij[0]]*1000,patch['fixed'][sel,ij[1]]*1000,label='Patch first 10 s');ax.scatter(patch['fixed'][di,ij[0]]*1000,patch['fixed'][di,ij[1]]*1000,c='r',label='Sustained >10 mm departure')
  ax.scatter(patch['fixed'][-1,ij[0]]*1000,patch['fixed'][-1,ij[1]]*1000,c='k',marker='x',label='Patch final');ax.scatter(patch['cube'][0,ij[0]]*1000,patch['cube'][0,ij[1]]*1000,c='r',marker='s',label='Cube centre')
  ax.set(xlabel='World X (mm)',ylabel='World '+('Y' if ij[1]==1 else 'Z')+' (mm)');ax.legend(fontsize=8)
 axs[0,0].set_title('D5-4: Spatial path comparison (fixed tool point)')
 axs[1,0].plot(patch['t'],near*1000);axs[1,0].axhline(10,color='r',ls='--');axs[1,0].set(xlabel='Policy time (s)',ylabel='Distance to Teacher pre-grasp path (mm)')
 axs[1,1].plot(patch['t'],tt[idx]);axs[1,1].set(xlabel='Policy time (s)',ylabel='Nearest Teacher path time (s)',title='Geometric match; not an inferred policy phase')
 fig.savefig(OUT/'d5_4_paths.png',dpi=160);plt.close(fig)
 # Hash only files read as evidence, then preserve analysis sources separately.
 inputs=[]
 for path in (PATCH,TEACHER,CONTROL):
  for f in ('metadata.json','signals.npz','evaluation/object.npy','evaluation/attach_events.json','evaluation/outcome.json'):
   inputs.append(path/f)
 inputs += [PATCH/'policy_commands.json',PATCH/'observations.json',TEACHER/'teacher_actions.jsonl',PATCH.parent/'robot.urdf']
 hashes={str(p.relative_to(ROOT)):sha(p) for p in inputs};save(OUT/'input_sha256.json',hashes)
 (OUT/'m2_d5_analyze.py').write_bytes(Path(__file__).read_bytes())
 print(json.dumps(dict(windows=windows,grasp=grasp,actions=action_windows,replacements=revisions,divergence=nearest_path),indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))

if __name__=='__main__':main()
