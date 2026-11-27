#!/usr/bin/env python3
"""D8/D9/D10 fixed-checkpoint diagnostics. No optimizer, dataset edits or ROS goals."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import cv2,numpy as np,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_d5_analyze import A,TEACHER,read,save,sha
from m2_d6_analyze import CHECKPOINT,EXPECTED_CHECKPOINT,H,shaped_geometry,metrics
from m2_d7_analyze import write_csv,checked_interp
from vla.probe import square224
from vla.inference_worker import live_rgb_view
from vla.data.alignment import interpolate
OUT=A/'m2_d8_d10_20261117'
TRAIN=set(yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())['training']['episodes'])
ANCHORS=[0.,4.,6.1,7.5,8.7]
AMPLITUDES=[.005,.01,.02]


class Engine:
    def __init__(self):
        import torch
        from vla.checkpoint import load
        from vla.models.clip_encoder import FrozenCLIP
        self.torch=torch;torch.set_num_threads(2)
        self.model,self.ck=load(CHECKPOINT,device='cuda')
        self.encoder=FrozenCLIP(yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())['clip']).to('cuda')
        self.before=self.hashes();self.text=self.encoder.texts(['pick the red cube'])
        assert sha(CHECKPOINT)==EXPECTED_CHECKPOINT and self.ck['visual_mode']=='patch'
        with torch.inference_mode():
            v=self.encoder.images(torch.zeros(1,3,224,224,dtype=torch.uint8))['patch']
            self.model.predict(v,self.text,torch.zeros(1,7,device='cuda'))
    def hashes(self):
        return dict(clip=self.encoder.state_hashes(),act={k:hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest() for k,v in self.model.state_dict().items()})
    def features(self,rgb):return self.encoder.images(self.torch.from_numpy(live_rgb_view(rgb)[None]))['patch']
    def predict(self,v,q):
        sn=self.ck['contract']['normalization']['state'];an=self.ck['contract']['normalization']['action']
        x=np.asarray(q,dtype=float)[None].copy();x[:,:6]=(x[:,:6]-sn['mean'])/sn['std']
        with self.torch.inference_mode():p=self.model.predict(v,self.text,self.torch.tensor(x,dtype=self.torch.float32,device='cuda'))[0].cpu().numpy()
        p[:,:6]=p[:,:6]*np.asarray(an['std'])+np.asarray(an['mean']);return p
    def finish(self,path):
        after=self.hashes();assert self.before==after and sha(CHECKPOINT)==EXPECTED_CHECKPOINT
        save(path,dict(before=self.before,after=after,checkpoint=EXPECTED_CHECKPOINT,training=False,latent='z=0'))


def image_rgb(path):
    bgr=cv2.imread(str(path));assert bgr is not None
    return cv2.cvtColor(square224(bgr),cv2.COLOR_BGR2RGB).transpose(2,0,1)


def get_episodes():
    episodes=[];hashes={str(CHECKPOINT.relative_to(ROOT)):sha(CHECKPOINT)}
    for row in csv.DictReader((A/'m1_z20/manifest.csv').open()):
        ep=row['episode_id'];p=A/'m1_z20'/row['path']
        for file,col in [('steps.npz','steps_sha256'),('signals.npz','signals_sha256'),('metadata.json','metadata_sha256')]:
            h=sha(p/file);assert h==row[col];hashes[str((p/file).relative_to(ROOT))]=h
        h=hashlib.sha256()
        for f in sorted((p/'rgb').glob('*.png')):h.update(bytes.fromhex(sha(f)))
        assert h.hexdigest()==row['rgb_sequence_sha256']
        meta=read(p/'metadata.json');s=dict(np.load(p/'steps.npz'));signals=dict(np.load(p/'signals.npz'))
        trace=[json.loads(l) for l in (p/'teacher_actions.jsonl').read_text().splitlines()]
        hashes[str((p/'teacher_actions.jsonl').relative_to(ROOT))]=sha(p/'teacher_actions.jsonl')
        approach=next(r['sim_s'] for r in trace if r['event']=='request' and r['phase']=='approach' and r['label']=='arm')
        # Position range over +/-100 ms distinguishes settled posture from instantaneous velocity noise.
        query=s['t_obs'][:,None]+np.linspace(-.1,.1,11)
        q,window_valid=interpolate(signals['joints'][:,0],signals['joints'][:,3:10],query,.02)
        span=np.ptp(q,axis=1)
        stationary=window_valid.all(1)&(span[:,:6].max(1)<=.001)&(span[:,6]<=.002)
        initial=(s['t_obs']<approach)&stationary
        episodes.append(dict(ep=ep,path=p,meta=meta,steps=s,signals=signals,approach=approach,
                             stationary=stationary,initial=initial,scene=row['scene'],train=ep in TRAIN))
    assert len(episodes)==30
    return episodes,hashes


def d8(engine,episodes,reuse):
    rows=[];stationary=[];groups={};checks={}
    for e in episodes:
        ep=e['ep'];s=e['steps'];n=len(s['t_obs']);dest=OUT/'D8'/f'{ep}.npz'
        if reuse and dest.exists():pred=np.load(dest)['prediction']
        else:
            pred=[]
            for i in range(n):
                rgb=image_rgb(e['path']/f'rgb/{s["frame_index"][i]:06d}.png')
                pred.append(engine.predict(engine.features(rgb),s['qg_actual'][i]))
            pred=np.array(pred);np.savez_compressed(dest,prediction=pred,initial=e['initial'],stationary=e['stationary'])
        if ep=='S0_00':
            baseline=np.load(A/'m2_d6_patch_20261117/Teacher_inference.npz')
            delta=float(abs(pred[baseline['step_id']]-baseline['prediction']).max());assert delta<1e-5;checks[ep]=delta
        for i in range(n):
            valid=s['action_mask'][i];err=abs(pred[i]-s['action'][i]);q=s['qg_actual'][i];target=s['action'][i]
            r=dict(episode=ep,scene=e['scene'],train=e['train'],step=i,t_s=float(s['t_obs'][i]-e['meta']['ready_sim']),
                   remaining_to_approach_s=float(e['approach']-s['t_obs'][i]),initial_hold=bool(e['initial'][i]),
                   pre_approach=bool(s['t_obs'][i]<e['approach']),
                   stationary=bool(e['stationary'][i]),valid_targets=int(valid.sum()),
                   arm_error_sum=float(err[valid,:6].sum()),g_error_sum=float(err[valid,6].sum()),
                   first_target_arm_mae_rad=float(err[1,:6].mean()) if valid[1] else None,
                   label_future_arm_rms_rad=float(np.sqrt(np.mean((target[valid,:6]-q[:6])**2))) if valid.any() else None)
            rows.append(r)
            if e['stationary'][i] and valid.all():
                rgb=image_rgb(e['path']/f'rgb/{s["frame_index"][i]:06d}.png')
                k=len(stationary);stationary.append(dict(row=r,rgb=rgb,q=q,target=target,prediction=pred[i]))
                groups.setdefault(('within_all_stationary',ep),[]).append(k)
                if e['initial'][i]:
                    groups.setdefault(('within_initial',ep),[]).append(k)
                    groups.setdefault(('across_initial_scene',e['scene']),[]).append(k)
        print('D8',ep,n,'initial',int(e['initial'].sum()),'stationary',int(e['stationary'].sum()),flush=True)
    write_csv(OUT/'D8/per_observation.csv',rows)
    pairs=[]
    for (kind,group),ids in groups.items():
        for ai,a in enumerate(ids):
            x=stationary[a]
            for b in ids[ai+1:]:
                y=stationary[b]
                if kind=='across_initial_scene' and x['row']['episode']==y['row']['episode']:continue
                qmax=float(abs(x['q'][:6]-y['q'][:6]).max());gdiff=float(abs(x['q'][6]-y['q'][6]))
                if qmax>.002 or gdiff>.004:continue
                rgb=float(np.abs(x['rgb'].astype(np.int16)-y['rgb'].astype(np.int16)).mean())
                if rgb>2.:continue
                delta=abs(x['target']-y['target'])
                pairs.append(dict(kind=kind,group=group,episode_a=x['row']['episode'],step_a=x['row']['step'],
                    episode_b=y['row']['episode'],step_b=y['row']['step'],rgb_mae_255=rgb,q_max_rad=qmax,g_abs=gdiff,
                    remaining_a_s=x['row']['remaining_to_approach_s'],remaining_b_s=y['row']['remaining_to_approach_s'],
                    chunk_arm_rms_rad=float(np.sqrt(np.mean(delta[:,:6]**2))),chunk_g_max=float(delta[:,6].max()),
                    predicted_chunk_arm_rms_rad=float(np.sqrt(np.mean((x['prediction'][:,:6]-y['prediction'][:,:6])**2))),
                    first_target_arm_max_rad=float(delta[1,:6].max()),conflict=bool(np.sqrt(np.mean(delta[:,:6]**2))>.02 or delta[:,6].max()>.05)))
    write_csv(OUT/'D8/near_observation_pairs.csv',pairs)
    pair_summary={}
    for kind in ['within_initial','within_all_stationary','across_initial_scene']:
        pair_summary[kind]={}
        for label,rgb,q,g in [('strict',.25,.0005,.001),('primary',1.,.001,.002),('loose',2.,.002,.004)]:
            pp=[p for p in pairs if p['kind']==kind and p['rgb_mae_255']<=rgb and p['q_max_rad']<=q and p['g_abs']<=g]
            allids={(p['episode_'+s],p['step_'+s]) for p in pp for s in ['a','b']}
            badids={(p['episode_'+s],p['step_'+s]) for p in pp if p['conflict'] for s in ['a','b']}
            pair_summary[kind][label]=dict(pairs=len(pp),conflicting_pairs=sum(p['conflict'] for p in pp),
                pair_conflict_fraction=sum(p['conflict'] for p in pp)/len(pp) if pp else None,
                samples_with_neighbor=len(allids),samples_with_conflict=len(badids),
                sample_conflict_fraction=len(badids)/len(allids) if allids else None)
    errors={}
    for split in ['all','six_training','other_24']:
        errors[split]={}
        for part in ['all','initial_hold','excluding_initial_hold','pre_approach','excluding_pre_approach']:
            rr=[r for r in rows if (split=='all' or r['train']==(split=='six_training')) and
                (part=='all' or (r['initial_hold']==(part=='initial_hold') if 'initial_hold' in part
                                 else r['pre_approach']==(part=='pre_approach')))]
            targets=sum(r['valid_targets'] for r in rr)
            errors[split][part]=dict(observations=len(rr),valid_targets=targets,
                arm_mae_rad=sum(r['arm_error_sum'] for r in rr)/(6*targets),
                g_mae=sum(r['g_error_sum'] for r in rr)/targets,
                first_target_arm_mae_rad=float(np.mean([r['first_target_arm_mae_rad'] for r in rr if r['first_target_arm_mae_rad'] is not None])))
    correlations={}
    for e in episodes:
        rr=[r for r in rows if r['episode']==e['ep'] and r['initial_hold']]
        correlations[e['ep']]=float(np.corrcoef([r['remaining_to_approach_s'] for r in rr],[r['label_future_arm_rms_rad'] for r in rr])[0,1])
    save(OUT/'D8/summary.json',dict(errors=errors,ambiguity=pair_summary,remaining_time_label_correlation=correlations,
        replay_checks=checks,stationary_samples=len(stationary),initial_samples=sum(r['initial_hold'] for r in rows),
        thresholds=dict(stationary_window_s=.2,stationary_arm_span_rad=.001,stationary_g_span=.002,
          conflict_chunk_arm_rms_rad=.02,conflict_chunk_g_max=.05),
        note='Exclusion is evaluation-only, not retraining. Other 24 episodes repeat the same three scene/trajectory families.'))


def d9(engine,reuse):
    rows=[];checks={}
    for name in ['E0','E1']:
        z=np.load(A/f'm2_d7_patch_20261117/{name}_swaps.npz');dest=OUT/'D9'/f'{name}.npz'
        inputs=[];preds=[]
        if reuse and dest.exists():preds=np.load(dest)['prediction']
        for i,(qt,qp) in enumerate(zip(z['teacher_qg'],z['policy_qg'])):
            qonly=qt.copy();qonly[:6]=qp[:6];gonly=qt.copy();gonly[6]=qp[6]
            qq=np.array([qt,qonly,gonly,qp]);inputs.append(qq)
            if not (reuse and dest.exists()):
                v=engine.torch.from_numpy(z['teacher_features'][i:i+1]).cuda()
                preds.append(np.array([engine.predict(v,q) for q in qq]))
        preds=np.array(preds);inputs=np.array(inputs)
        checks[name]=dict(baseline=float(abs(preds[:,0]-z['prediction'][:,0]).max()),qg=float(abs(preds[:,3]-z['prediction'][:,2]).max()))
        assert max(checks[name].values())<1e-5
        np.savez_compressed(dest,prediction=preds,input_qg=inputs,t=z['policy_t'],teacher_t=z['teacher_t'])
        pg=shaped_geometry(preds);cg=shaped_geometry(inputs)
        obj=np.load(TEACHER/'evaluation/object.npy');cube=checked_interp(obj[:,0],obj[:,1:4],read(TEACHER/'metadata.json')['ready_sim']+z['teacher_t'],.1)
        for i in range(len(preds)):
            for k,condition in enumerate(['baseline','Q_only','G_only','Q_plus_G']):
                r=dict(run=name,pair=i,t_s=float(z['policy_t'][i]),condition=condition)
                r.update(metrics(preds[i,k],{key:v[i,k] for key,v in pg.items()},{key:v[i,k] for key,v in cg.items()},cube[i]))
                r['first_target_arm_l2_from_baseline_rad']=float(np.linalg.norm(preds[i,k,1,:6]-preds[i,0,1,:6]))
                r['first_target_fixed_tcp_from_baseline_mm']=float(np.linalg.norm(pg['fixed'][i,k,1]-pg['fixed'][i,0,1])*1000)
                r['first_target_g_from_baseline']=float(preds[i,k,1,6]-preds[i,0,1,6])
                r['already_closing']=bool(inputs[i,k,6]<.98)
                rows.append(r)
    write_csv(OUT/'D9/conditions.csv',rows);save(OUT/'D9/replay_checks.json',checks)


def d10_cases(episodes):
    e=next(e for e in episodes if e['ep']=='S0_00');s=e['steps'];ts=s['t_obs']-e['meta']['ready_sim'];cases=[]
    for anchor in ANCHORS:
        i=int(np.argmin(abs(ts-anchor)));q=s['qg_actual'][i]
        for joint,amount in [(-1,0.)]+[(j,sign*a) for j in range(6) for a in AMPLITUDES for sign in [-1,1]]:
            target=q.copy()
            if joint>=0:target[joint]+=amount
            cases.append(dict(case_id=f'a{anchor:g}_j{joint+1}_{amount:+.3f}',anchor=anchor,step=i,t_s=float(ts[i]),
                joint=joint,delta=amount,qg=target.tolist(),teacher_qg=q.tolist(),teacher_action=s['action'][i].tolist(),
                rgb=str(e['path']/f'rgb/{s["frame_index"][i]:06d}.png')))
    return cases


def d10(engine,episodes,reuse):
    cases=d10_cases(episodes);save(OUT/'D10/cases.json',cases);dest=OUT/'D10/offline.npz'
    if reuse and dest.exists():return
    features={};pred=[]
    for c in cases:
        if c['anchor'] not in features:features[c['anchor']]=engine.features(image_rgb(Path(c['rgb'])))
        pred.append(engine.predict(features[c['anchor']],c['qg']))
    np.savez_compressed(dest,prediction=np.array(pred),input_qg=np.array([c['qg'] for c in cases]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--reuse',action='store_true');args=p.parse_args()
    OUT.mkdir(exist_ok=args.reuse)
    for part in ['D8','D9','D10']:(OUT/part).mkdir(exist_ok=True)
    episodes,hashes=get_episodes();save(OUT/'source_hashes.json',hashes)
    engine=Engine();d8(engine,episodes,args.reuse);d9(engine,args.reuse);d10(engine,episodes,args.reuse)
    engine.finish(OUT/'offline_model_integrity.json')
    assert all(sha(ROOT/k)==v for k,v in hashes.items())
    print('Offline D8/D9/D10 complete',flush=True)


if __name__=='__main__':main()
