#!/usr/bin/env python3
"""D1/D2/D4: immutable matched checkpoints and original ROS data; no training."""
import argparse,collections,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from m2_diagnostic_common import raw_state,read,save,phase_at
from vla.checkpoint import load
from vla.contracts import ChunkGate,ContractError
from vla.diagnostics import motion_details,crossing_time
from vla.probe import sha256
A=ROOT/'experiments/vla/artifacts'


def metrics(pred,target,mask):
    e=np.abs(pred-target)[mask]
    return dict(arm_mae_rad=float(e[:,:6].mean()),arm_max_rad=float(e[:,:6].max()),arm_p95_rad=float(np.percentile(e[:,:6],95)),gripper_mae=float(e[:,6].mean()),gripper_max=float(e[:,6].max()),valid_targets=len(e))


def decode(model,v,text,state,z,mask=None):
    visual=model.visual_proj(v)
    visual=visual[:,None,:] if model.visual_mode=='global' else visual+model.patch_position
    tokens=torch.cat([visual+model.modality[0],model.text_proj(text)[:,None,:]+model.modality[1],model.state_proj(state)[:,None,:]+model.modality[2],model.latent_proj(z)[:,None,:]+model.modality[3]],1)
    raw=model.action_head(model.decoder(model.queries[None].expand(len(state),-1,-1),model.context(tokens),tgt_key_padding_mask=None if mask is None else ~mask))
    return torch.cat([raw[...,:6],raw[...,6:].sigmoid()],-1)


def gripper_events(path,cfg):
    trace=[json.loads(l) for l in (path/'teacher_actions.jsonl').read_text().splitlines()]
    s=np.load(path/'signals.npz')['gripper'];t=s[:,0];g=(s[:,3]-cfg['gripper']['closed_rad'])/(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad']);out=[]
    for row in trace:
        if row['event']!='request' or row['label']!='gripper':continue
        start=row['sim_s'];end=next(x['sim_s'] for x in trace if x['event']=='result' and x['label']=='gripper' and x['phase']==row['phase'])
        initial=float(np.interp(start,t,g));target=(row['goal']['trajectory']['points'][-1]['positions'][0]-cfg['gripper']['closed_rad'])/(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad'])
        if abs(target-initial)<.01:continue
        threshold=(initial+target)/2;direction=np.sign(target-initial);ix=(t>=start-.02)&(t<=end+.02);cross=crossing_time(t[ix],g[ix],threshold,direction)
        if cross is None:raise ValueError('Teacher crossing absent')
        out.append(dict(phase=row['phase'],time=cross,threshold=threshold,direction=float(direction),start=start,end=end))
    return out


def event_errors(pred,mask,data,teacher_events):
    rows=[]
    for i,ep in enumerate(data['episode_ids']):
        ts=float(data['t_obs'][i])+.1*np.arange(1,17);valid=mask[i];ts=ts[valid];g=pred[i,valid,6]
        for e in teacher_events[ep]:
            if len(ts)<2 or not ts[0]<=e['time']<=ts[-1]:continue
            crossing=crossing_time(ts,g,e['threshold'],e['direction'])
            rows.append(dict(episode=ep,step=int(data['step_ids'][i]),phase=e['phase'],teacher_crossing=e['time'],predicted_crossing=crossing,error_s=None if crossing is None else crossing-e['time']))
    errors=[abs(r['error_s']) for r in rows if r['error_s'] is not None]
    return dict(windows=len(rows),missing_crossings=sum(r['error_s'] is None for r in rows),timing_mae_s=float(np.mean(errors)) if errors else None,timing_max_s=max(errors) if errors else None,events=rows)


def d4(out,data,cfg):
    target=data['physical_action'].numpy();mask=data['mask'].numpy();norm=data['contract']['normalization']['action'];allpred={};result={}
    teacher_events={ep:gripper_events(A/'m1_z20/episodes'/ep,cfg) for ep in sorted(set(data['episode_ids']))}
    for mode in ('global','patch'):
        model,ck=load(A/f'm2_{mode}_matched/best.pt',device='cuda');before={k:v.clone() for k,v in model.state_dict().items()}
        conditions=['z0','posterior_mean','z0_training_mask','posterior_mean_training_mask']+[f'posterior_sample_{j:02d}' for j in range(16)]
        results={k:[] for k in conditions};stats=[];delta=0.
        with torch.inference_mode():
            for begin in range(0,len(mask),128):
                sl=slice(begin,begin+128);v=data[mode+'_features'][sl].cuda();text=data['text_features'][sl].cuda();s=data['state'][sl].cuda();a=data['action'][sl].cuda();m=data['mask'][sl].cuda()
                mu,lv=model.encode_posterior(s,a,m);stats.append(torch.stack([mu.abs().mean(),lv.abs().mean(),(-.5*(1+lv-mu.square()-lv.exp()).sum(-1)).mean()]).cpu().numpy())
                z0=torch.zeros_like(mu)
                for name in conditions:
                    if name.startswith('posterior_sample'):
                        j=int(name.rsplit('_',1)[1]);gen=torch.Generator(device='cuda').manual_seed(20261117+j*100000+begin);z=mu+torch.randn(mu.shape,generator=gen,device='cuda')*torch.exp(.5*lv)
                    else:z=mu if 'posterior_mean' in name else z0
                    prediction=decode(model,v,text,s,z,m if 'training_mask' in name else None)
                    if name=='z0':delta=max(delta,float((prediction-model.predict(v,text,s)).abs().max()))
                    p=prediction.cpu().numpy();p[:,:,:6]=p[:,:,:6]*np.array(norm['std'])+np.array(norm['mean']);results[name].append(p)
        predictions={k:np.concatenate(v) for k,v in results.items()};allpred[mode]=predictions['z0'];np.savez_compressed(out/f'd4_{mode}_predictions.npz',**predictions)
        changed=sum(not torch.equal(before[k],v) for k,v in model.state_dict().items());assert changed==0 and delta==0
        summary={k:metrics(v,target,mask) for k,v in predictions.items()};events={k:event_errors(predictions[k],mask,data,teacher_events) for k in ('z0','posterior_mean','posterior_sample_00')}
        sample_rows=[summary[k] for k in conditions if k.startswith('posterior_sample')]
        sample_metrics={key:dict(mean=float(np.mean([r[key] for r in sample_rows])),minimum=float(min(r[key] for r in sample_rows)),maximum=float(max(r[key] for r in sample_rows))) for key in ('arm_mae_rad','arm_max_rad','gripper_mae','gripper_max')}
        per_episode={ep:{k:metrics(predictions[k][np.array(data['episode_ids'])==ep],target[np.array(data['episode_ids'])==ep],mask[np.array(data['episode_ids'])==ep]) for k in ('z0','posterior_mean','posterior_sample_00')} for ep in sorted(set(data['episode_ids']))}
        result[mode]=dict(metrics=summary,posterior_samples=sample_metrics,events=events,per_episode=per_episode,posterior_stats_batch_mean=dict(zip(('mean_abs_mu','mean_abs_logvar','KL'),np.mean(stats,0))),decoder_equivalence_max=delta,changed_model_tensors=changed)
        print('D4',mode,summary['z0'],summary['posterior_mean'],sample_metrics,flush=True)
    save(out/'d4.json',result);return allpred


def aggregate_d1(rows):
    result={}
    for label in ('teacher','policy'):
        valid=[r for r in rows if r['eligible']];bad=[r for r in valid if r[label]['first_reason'] is not None]
        kinds=collections.Counter(e['kind'] for r in valid for e in r[label]['events'])
        result[label]=dict(eligible=len(valid),rejected=len(bad),rejection_rate=len(bad)/len(valid) if valid else None,first_reasons=dict(collections.Counter(r[label]['first_reason'] for r in bad)),all_violation_kinds=dict(kinds))
    valid=[r for r in rows if r['eligible']];errs=[r['error'] for r in valid]
    result['first_K_error']=dict(arm_mae_rad=float(np.mean([r['arm_mae_rad'] for r in errs])),arm_max_rad=max(r['arm_max_rad'] for r in errs),gripper_mae=float(np.mean([r['gripper_mae'] for r in errs])),gripper_max=max(r['gripper_max'] for r in errs)) if errs else None
    return result


def d1(out,data,predictions,cfg):
    summary={};episodes={}
    for ep in sorted(set(data['episode_ids'])):
        path=A/'m1_z20/episodes'/ep;states,_=raw_state(path,cfg);episodes[ep]=(path,states,np.load(path/'steps.npz'))
    for mode in ('global','patch'):
        rollouts=[c for p in (A/f'm2_rollout_{mode}_matched').glob('S*/policy_commands.json') for c in read(p)]
        delay=np.array([c['post_inference_sim']-c['decision_sim'] for c in rollouts]);mode_result={}
        for name,latency in [('zero_extra_latency',0.),('common_32ms_sim_latency',.032),('observed_median_sim_latency',float(np.median(delay))),('observed_p95_sim_latency',float(np.percentile(delay,95)))]:
            rows=[]
            for i,ep in enumerate(data['episode_ids']):
                path,states,steps=episodes[ep];step=int(data['step_ids'][i]);obs=float(steps['t_obs'][step]);dispatch=float(steps['t_decision'][step])+latency;start=dispatch+.02
                available=states[(states[:,1]<=dispatch+1e-10)&(states[:,0]<=dispatch+1e-10)]
                if not len(available):raise ValueError('No causal joint state')
                state=available[-1];gate=ChunkGate(ep);pred=predictions[mode][i];teacher=steps['action'][step];selected,times,ix=gate.select(pred,obs,dispatch,ep,0,cfg)
                row=dict(episode=ep,step=step,t_obs=obs,dispatch=dispatch,start=start,actual_stamp=state[0],actual_receipt=state[1],phase=phase_at(path,obs),indices=ix.tolist(),eligible=bool(len(ix)==cfg['timing']['execute_steps'] and steps['action_mask'][step,ix].all()))
                if row['eligible']:
                    for label,actions in [('policy',selected),('teacher',teacher[ix])]:row[label]=motion_details(actions,times,state[2:9],start,state[9:16],cfg)
                    row['error']=metrics(selected[None],teacher[ix][None],np.ones((1,len(ix)),bool))
                rows.append(row)
            with (out/f'd1_{mode}_{name}.jsonl').open('w') as f:
                for r in rows:f.write(json.dumps(r)+'\n')
            mode_result[name]=dict(added_sim_latency_s=latency,excluded=len(rows)-sum(r['eligible'] for r in rows),overall=aggregate_d1(rows),phases={p:aggregate_d1([r for r in rows if r['phase']==p]) for p in sorted(set(r['phase'] for r in rows))})
        summary[mode]=mode_result;print('D1',mode,mode_result['zero_extra_latency']['overall'],flush=True)
    save(out/'d1.json',summary)


def d2(out,cfg):
    summary={};all_events=[]
    for mode in ('global','patch'):
        for scene in ('S0','S1','S2'):
            path=A/f'm2_rollout_{mode}_matched/{scene}_00';commands=read(path/'policy_commands.json');states,events=raw_state(path,cfg,True);sent=[e for e in events if e['event']=='learned_chunk'];abort=next(e for e in events if e['event']=='policy_abort');rows=[];prev=None;discrepancies=[]
            for idx,c in enumerate(commands):
                matching=[e for e in sent if abs(e['t_obs']-c['t_obs'])<1e-8];event=matching[0] if matching else abort;state=event['last_joint'];start=c['post_inference_sim']+.02;ix=c['selected_indices'];targets=np.array(c['predicted_chunk'])[ix];times=np.array(c['absolute_times'])
                if not len(ix):continue
                detail=motion_details(targets,times,state['q'],start,state['velocity'],cfg)
                executed=bool(c.get('execution',{}).get('ok'));expected=None if matching else abort['reason'];verified=detail['first_reason']==expected
                if not verified:discrepancies.append(dict(command=idx,expected=expected,computed=detail['first_reason']))
                row=dict(command=idx,executed=executed,event_bag_id=event['bag_id'],state_bag_id=state['bag_id'],state_stamp=state['stamp'],state_receipt=state['receipt'],scheduled_header_start=start,header_source='post_inference_sim + 0.02 from frozen runtime source',actual_qg=state['q'],actual_velocity=state['velocity'],target_times=times,selected_targets=targets,detail=detail)
                if prev:
                    pt=np.array(prev['absolute_times']);pa=np.array(prev['predicted_chunk'])[prev['selected_indices']]
                    old_t=prev['t_obs']+.1*np.arange(1,17);inside=(times>=old_t[0])&(times<=old_t[-1]);old=np.column_stack([np.interp(times[inside],old_t,np.array(prev['predicted_chunk'])[:,j]) for j in range(7)])
                    row.update(header_gap_from_previous_target_s=start-pt[-1],first_target_minus_previous_last=targets[0]-pa[-1],actual_minus_previous_last=state['q']-pa[-1],overlap_times=times[inside],revision_at_same_future_time=targets[inside]-old)
                for ev in detail['events']:
                    all_events.append(dict(mode=mode,scene=scene,command=idx,executed=executed,**ev,boundary=('initial_entry' if idx==0 else 'chunk_boundary') if ev['location']=='entry_boundary' else ev['location']))
                rows.append(row)
                if executed:prev=c
            save(out/f'd2_{mode}_{scene}_commands.json',rows)
            e=abort;rgb=e['last_rgb'];stale=dict(reason=e['reason'],sim=e['sim_s'],last_rgb=rgb,age_s=e['sim_s']-rgb['stamp'],receipt_lag_s=rgb['receipt']-rgb['stamp'])
            if e['reason']=='stale_image':
                import csv
                frames=list(csv.DictReader((path/'frames.csv').open()));near=[r for r in frames if e['sim_s']-.5<float(r['stamp'])<e['sim_s']+.5];stale['nearby_frames']=near
            evs=[e for e in all_events if e['mode']==mode and e['scene']==scene]
            summary[mode+'_'+scene]=dict(commands=len(rows),sent=sum(r['executed'] for r in rows),validator_discrepancies=discrepancies,violations=len(evs),violation_locations=dict(collections.Counter(e['boundary'] for e in evs)),violation_kinds=dict(collections.Counter(e['kind'] for e in evs)),abort=stale,misattached_rejection=[i for i,c in enumerate(commands) if c.get('execution',{}).get('ok') and c.get('rejection')])
            print('D2',mode,scene,summary[mode+'_'+scene],flush=True)
    save(out/'d2_all_violations.json',all_events);save(out/'d2.json',summary)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--parts',nargs='+',default=['d1','d2','d4']);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);cfg=read(A/'m2_rollout_global_matched/protocol.json')['execution_contract'];data=torch.load(A/'m2_cache/features.pt',map_location='cpu',weights_only=True)
    inputs=[A/'m2_cache/features.pt']+[A/f'm2_{m}_matched/best.pt' for m in ('global','patch')];before={str(p.relative_to(ROOT)):sha256(p) for p in inputs}
    if 'd4' in args.parts:pred=d4(out,data,cfg)
    else:pred={m:np.load(out/f'd4_{m}_predictions.npz')['z0'] for m in ('global','patch')} if 'd1' in args.parts else {}
    if 'd1' in args.parts:d1(out,data,pred,cfg)
    if 'd2' in args.parts:d2(out,cfg)
    after={str(p.relative_to(ROOT)):sha256(p) for p in inputs};assert before==after
    save(out/'offline_integrity.json',dict(before=before,after=after,changed_files=0,scope='Six matched training episodes; no held-out or physical success inference',posterior_draws=16))
if __name__=='__main__':main()
