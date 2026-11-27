#!/usr/bin/env python3
"""Read-only independent audit of revised M2 execution artifacts."""
import argparse,collections,csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from vla.contracts import validate_motion
from vla.diagnostics import motion_details
from vla.probe import sha256,square224
from m2_diagnostic_common import read,save


def episode(path,cfg):
    meta=read(path/'metadata.json');commands=read(path/'policy_commands.json');observations=read(path/'observations.json');events=read(path/'episode_events.json')
    sent=[r for r in commands if 'execution' in r];assert all('rejection' not in r for r in sent)
    issues=[];violations=[]
    for i,r in enumerate(sent):
        selected=np.array(r['predicted_chunk'])[r['selected_indices']];times=np.array(r['absolute_times']);expected=r['t_obs']+(np.array(r['selected_indices'])+1)*cfg['timing']['dt_s']
        if not np.allclose(times,expected,atol=1e-9,rtol=0):issues.append([i,'target_times_rebased'])
        if not np.all(times>r['post_inference_sim']+cfg['timing']['lead_time_s']):issues.append([i,'lead_time'])
        age=r['header_start_sim']-r['state_stamp']
        if not -1e-9<=age<=.02+1e-9:issues.append([i,'stale_feedback',age])
        if r['post_inference_sim']-r['t_obs']>.1+1e-9:issues.append([i,'stale_prediction'])
        try:validate_motion(selected,times,r['current_qg'],r['header_start_sim'],cfg,current_velocity=r['current_velocity'])
        except ValueError as exc:issues.append([i,'sent_invalid',str(exc)])
        if not all(r['execution']['accepted']):issues.append([i,'partial_acceptance'])
        for v in r['execution']['results']:
            if v is None or v['status'] not in (4,5) or v['error_code']!=0:issues.append([i,'unexpected_terminal',v])
    for o in observations:
        if not 0<=o['age_s']<=.1+1e-9:issues.append(['observation_age',o])
    gaps=np.array([b['header_start_sim']-a['absolute_times'][-1] for a,b in zip(sent,sent[1:])]);age=np.array([r['header_start_sim']-r['state_stamp'] for r in sent]);j=np.load(path/'signals.npz')['joints'];active=j[(j[:,0]>=meta['ready_sim'])&(j[:,0]<=meta['execution']['active_end_sim'])]
    raw_bad=active[(active[:,9]<-.0001)|(active[:,9]>1.0001)]
    if len(raw_bad) and meta['execution']['measured_state_fault'] is None:issues.append(['raw_range_exceeded_without_fault',len(raw_bad)])
    rejected=[]
    for r in commands:
        if 'rejection' in r and 'current_qg' in r:
            detail=motion_details(np.array(r['predicted_chunk'])[r['selected_indices']],r['absolute_times'],r['current_qg'],r['header_start_sim'],r['current_velocity'],cfg)
            rejected.append(dict(reason=r['rejection'],t_obs=r['t_obs'],detail=detail))
    state_lag=active[:,1]-active[:,0];raw_gaps=np.diff(active[:,0])
    wall_offsets=[]
    for e in events:
        if e['event'] not in ('learned_chunk','teacher_chunk'):continue
        k=np.searchsorted(j[:,0],e['sim_s'])
        if k<len(j) and abs(j[k,0]-e['sim_s'])<.005:wall_offsets.append(j[k,2]-e['wall_monotonic_s'])
    if not np.isfinite(j).all() or np.any(np.diff(j[:,0])<=0):issues.append(['invalid_raw_joint_time_axis'])
    if raw_gaps.max()>.02+1e-9:issues.append(['raw_joint_gap_above_alignment_window',float(raw_gaps.max())])
    frames=list(csv.DictReader((path/'frames.csv').open()))
    recorded_stamps={round(float(f['stamp']),9) for f in frames}
    frame_by_stamp={round(float(f['stamp']),9):f for f in frames}
    unmatched=[o['t_obs'] for o in observations if round(o['t_obs'],9) not in recorded_stamps]
    if not meta['execution']['teacher_reference']:
        for o in observations:
            if 'policy_rgb_sha256' not in o or sha256(path/o['policy_rgb'])!=o['policy_rgb_sha256']:issues.append(['policy_input_image_integrity',o['t_obs']])
            image=cv2.imread(str(path/o['policy_rgb']))
            if image is None or image.shape!=(224,224,3):issues.append(['policy_image_shape',o['t_obs']])
            raw=frame_by_stamp.get(round(o['t_obs'],9))
            if raw and not np.array_equal(image,square224(cv2.imread(str(path/raw['filename'])))):issues.append(['policy_image_differs_from_raw',o['t_obs']])
    missing_png=[f['filename'] for f in frames if not (path/f['filename']).is_file()]
    if missing_png:issues.append(['missing_png',missing_png])
    result=dict(path=str(path.relative_to(ROOT)),scene=meta['scene'],success=meta['success'],execution=meta['execution'],commands=len(commands),sent=len(sent),issues=issues,
        selected_targets_valid=len(sent),raw_unmatched_observation_stamps=unmatched,raw_wall_relative_to_control_p95_s=float(np.percentile(wall_offsets,95)) if wall_offsets else None,raw_wall_relative_to_control_max_s=max(wall_offsets,default=None),source_observation_age_max_s=max((o['age_s'] for o in observations),default=None),dispatch_feedback_age_max_s=float(age.max()) if len(age) else None,
        expired_predictions=sum(e['event']=='prediction_expired' for e in events),goal_gap_p50_s=float(np.median(gaps)) if len(gaps) else None,goal_gap_max_s=float(gaps.max()) if len(gaps) else None,
        positive_goal_gaps=int((gaps>0).sum()),raw_recording_lag_max_s=float(state_lag.max()),raw_recording_lag_p95_s=float(np.percentile(state_lag,95)),raw_joint_gap_max_s=float(raw_gaps.max()),raw_joint_gaps_over_2ms=int((raw_gaps>.002+1e-9).sum()),actual_gripper_min=float(active[:,9].min()),actual_gripper_max=float(active[:,9].max()),raw_gripper_out_of_range_samples=len(raw_bad),
        controller_statuses=dict(collections.Counter(v['status'] for r in sent for v in r['execution']['results'] if v)),contacts=len(read(path/'contacts.json')),rejected_commands=rejected,outcome=read(path/'evaluation/outcome.json'))
    assert not issues,(path,issues)
    assert meta['execution']['cancel_verified']
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'experiments/vla/artifacts/m2_execution_fix');args=p.parse_args();root=args.root;rows={}
    for name in ('teacher_isolated','global_isolated','patch_isolated'):
        run=root/name;protocol=read(run/'protocol.json');cfg=protocol['execution_contract'];progress=read(run/'progress.json');assert progress['completed'];rows[name]=[episode(ROOT/r['path'],cfg) for r in progress['rollouts']]
        clip=read(run/'clip_integrity.json');assert clip['before']==clip['after'] and clip['changed_tensors']==0
    preserved=[]
    for mode in ('global','patch'):
        p=ROOT/f'experiments/vla/artifacts/m2_{mode}_matched';result=read(p/'result.json');h=sha256(p/'best.pt');assert h==result['checkpoint_sha256'];preserved.append(dict(mode=mode,checkpoint_sha256=h))
    report=dict(runs=rows,checkpoints=preserved,passed=True,notes='Cancelled status 5 is expected for replaced or final stopped goals; it does not assert every target was reached. Physical task scoring is independent.')
    save(root/'execution_audit_isolated.json',report)
    for name,rr in rows.items():print(name,[(r['scene'],r['success'],r['execution']['reason'],r['sent'],r['goal_gap_p50_s'],r['dispatch_feedback_age_max_s']) for r in rr])
if __name__=='__main__':main()
