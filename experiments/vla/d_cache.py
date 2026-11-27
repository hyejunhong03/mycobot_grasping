#!/usr/bin/env python3
"""P1-2: rephase the D-collection episodes and cache their frozen CLIP features (fp16).

Same procedure as the M3 cache C (m3_train.rephase + m2_cache.run), so D episodes and the 46
B1+M3 episodes are directly comparable:
  * rephase: b1_rephase.onset_and_frame (observations start at the actual approach onset)
  * features: vla.data.dataset.EpisodeSamples preprocessing, FrozenCLIP patch (49x768) + global
  * normalization: frozen to cache C's contract (the B0 constants) -> same contract, so E4's
    validation_R5.pt and the runtime are unchanged
  * xy supervision: e_common.aligned_xy on evaluation/object.npy (same as e_prepare.py)
Patch/global features are stored as fp16 (cache C itself stays fp32 and is converted at load).
Cache C is NOT duplicated: d_train.py concatenates C + this cache.

    python3 experiments/vla/d_cache.py rephase
    python3 experiments/vla/d_cache.py cache
"""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from b1_rephase import onset_and_frame
from vla.data.alignment import make_steps,desired
from m2_d5_analyze import sha,save
from e_common import aligned_xy

A=ROOT/'experiments/vla/artifacts';D=A/'d_collect_20261125';C=A/'m3_expand_20261123/cache/C'
REPH=D/'rephased';CACHE=D/'cache'
XY_CENTER=[0.18,0.0];XY_SCALE=0.05;XY_MAX_AGE=0.1   # = configs/vla/e4_combined.yaml


def rgb_digest(path):
    d=hashlib.sha256()
    for p in sorted((path/'rgb').glob('*.png')):d.update(bytes.fromhex(sha(p)))
    return d.hexdigest()


def collected():
    """Successful D episodes in plan order (order = farthest-point order, so a prefix covers the region)."""
    eps=json.loads((D/'progress.json').read_text())['episodes'];return sorted(eps,key=lambda e:e['order'])


def rephase(limit=None):
    plan=yaml.safe_load((ROOT/'configs/vla/b_series.yaml').read_text());m1=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    (REPH/'episodes').mkdir(parents=True,exist_ok=True);rows=[];audit=[]
    for e in collected()[:limit]:
        name=e['id'];p=D/'episodes'/name;dest=REPH/'episodes'/name
        if not (dest/'steps.npz').exists():
            dest.mkdir(exist_ok=True)
            meta=json.loads((p/'metadata.json').read_text());signals=dict(np.load(p/'signals.npz'))
            frames=[{**r,'stamp':float(r['stamp']),'received_sim':float(r['received_sim'])} for r in csv.DictReader((p/'frames.csv').open())]
            trace=[json.loads(l) for l in (p/'teacher_actions.jsonl').read_text().splitlines()]
            al=onset_and_frame(signals,frames,meta,trace,plan['initial_alignment'])
            steps,report=make_steps(signals,frames,al['first_decision_sim'],meta['end_sim'],robot,m1['alignment'],first_observation=al['first_frame_stamp'],first_decision=al['first_decision_sim'])
            target,valid,_=desired(signals,steps['action_time'],robot,m1['alignment']['max_reference_gap_s']);valid&=steps['action_time']<=meta['end_sim']
            assert np.array_equal(valid,steps['action_mask']) and np.allclose(target[valid],steps['action'][valid],atol=1e-12,rtol=0)
            np.savez_compressed(dest/'steps.npz',**steps)
            meta.update(source_episode=str(p),ready_sim=al['first_decision_sim'],episode_start_sim=al['first_frame_stamp'],initial_qg=steps['qg_actual'][0].tolist(),rephase=al)
            save(dest/'metadata.json',meta);save(dest/'alignment.json',report)
            for n in ['rgb','signals.npz','frames.csv','teacher_actions.jsonl','episode_events.json','evaluation']:
                if not (dest/n).exists():os.symlink(p/n,dest/n,target_is_directory=(p/n).is_dir())
            audit.append(dict(episode=name,steps=len(steps['t_obs']),**al));print('rephased',name,len(steps['t_obs']),flush=True)
        rows.append(dict(episode_id=name,steps_sha256=sha(dest/'steps.npz'),metadata_sha256=sha(dest/'metadata.json'),rgb_sequence_sha256=rgb_digest(p)))
    with (REPH/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    old=json.loads((REPH/'rephase_audit.json').read_text())['episodes'] if (REPH/'rephase_audit.json').exists() else []
    save(REPH/'rephase_audit.json',dict(episodes=old+audit,procedure='b1_rephase.onset_and_frame unchanged (as m3_train.rephase)'))
    print(f'REPHASE COMPLETE {len(rows)} episodes',flush=True)


def cache(out=CACHE,limit=None):
    from vla.data.dataset import EpisodeSamples
    from vla.models.clip_encoder import FrozenCLIP
    if (out/'features.pt').exists():print('cache exists',out);return
    meta_c=json.loads((C/'cache.json').read_text());contract=meta_c['contract'];config=meta_c['config']
    camera=yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text());assert contract['camera']==camera
    norm=contract['normalization'];smean,sstd=np.array(norm['state']['mean']),np.array(norm['state']['std']);amean,astd=np.array(norm['action']['mean']),np.array(norm['action']['std'])
    manifest={r['episode_id']:r for r in csv.DictReader((REPH/'manifest.csv').open())}
    order=[e['id'] for e in collected() if e['id'] in manifest][:limit]
    torch.set_num_threads(4);dev='cuda' if torch.cuda.is_available() else 'cpu'
    clip=FrozenCLIP(config['clip']).to(dev).eval();before=clip.state_hashes()
    lang={};G=[];Pt=[];T=[];S=[];Ac=[];M=[];ids=[];sids=[];tob=[];XY=[];XM=[];prov={};zero=0
    for name in order:
        path=REPH/'episodes'/name;row=manifest[name]
        for key,f in [('steps_sha256','steps.npz'),('metadata_sha256','metadata.json')]:
            if sha(path/f)!=row[key]:raise ValueError(f'{name}: integrity mismatch {f}')
        meta=json.loads((path/'metadata.json').read_text())
        if meta['camera']!=camera or meta['split']!='train':raise ValueError(f'{name}: wrong camera or split')
        ds=EpisodeSamples(path);times=np.load(path/'steps.npz')['t_obs']
        if meta['language'] not in lang:lang[meta['language']]=clip.texts([meta['language']]).cpu()
        keep=[i for i in range(len(ds)) if ds.steps['action_mask'][i].any()];zero+=len(ds)-len(keep)
        for b in range(0,len(keep),32):
            batch=[ds[i] for i in keep[b:b+32]]
            with torch.no_grad():feat=clip.images(torch.from_numpy(np.stack([x['rgb'] for x in batch])))
            G.append(feat['global'].cpu().half());Pt.append(feat['patch'].cpu().half());T.append(lang[meta['language']].expand(len(batch),-1))
            S.extend(x['qg_actual'] for x in batch);Ac.extend(x['action'] for x in batch);M.extend(x['action_mask'] for x in batch)
        ids.extend([name]*len(keep));sids.extend(keep);tob.extend(float(times[i]) for i in keep)
        xy,valid=aligned_xy(np.load(path/'evaluation/object.npy'),times[keep],XY_MAX_AGE);XY.append(xy);XM.append(valid)
        prov[name]={k:row[k] for k in ('steps_sha256','metadata_sha256','rgb_sequence_sha256')}
        print(f'CACHE {name}: {len(keep)} obs (total {len(S)})',flush=True)
    after=clip.state_hashes()
    if before!=after:raise RuntimeError('Frozen CLIP state changed')
    obs=np.asarray(S);act=np.asarray(Ac);mask=np.asarray(M);phys_s=obs.copy();phys_a=act.copy()
    obs[:,:6]=(obs[:,:6]-smean)/sstd;act[...,:6]=(act[...,:6]-amean)/astd;act[~mask]=0
    xy=np.concatenate(XY);xm=np.concatenate(XM)
    payload=dict(global_features=torch.cat(G),patch_features=torch.cat(Pt),text_features=torch.cat(T),
                 state=torch.from_numpy(obs),action=torch.from_numpy(act),mask=torch.from_numpy(mask),
                 physical_state=torch.from_numpy(phys_s),physical_action=torch.from_numpy(phys_a),
                 xy=torch.tensor((xy-np.array(XY_CENTER))/XY_SCALE,dtype=torch.float32),xy_mask=torch.from_numpy(xm),
                 episode_ids=ids,step_ids=sids,t_obs=tob,contract=contract,config=config)
    out.mkdir(parents=True,exist_ok=True);tmp=out/'features.pt.tmp';torch.save(payload,tmp);tmp.replace(out/'features.pt')
    save(out/'cache.json',dict(samples=len(obs),episodes=order,excluded_all_padding=zero,xy_valid=int(xm.sum()),
         feature_dtype='float16 (patch, global); everything else as cache C',normalization='frozen = cache C contract (B0 constants)',
         xy=dict(center_m=XY_CENTER,scale_m=XY_SCALE,max_age_s=XY_MAX_AGE),source_dataset=str(REPH),
         source_manifest_sha256=sha(REPH/'manifest.csv'),source_hashes=prov,base_cache=str(C),base_cache_sha256=meta_c['cache_sha256'],
         clip_before=before,clip_after=after,cache_sha256=sha(out/'features.pt'),contract=contract))
    for s in ['vla/models/clip_encoder.py','vla/data/dataset.py','experiments/vla/d_cache.py']:
        dst=out/'source_snapshot'/s;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/s).read_bytes())
    print(f'CACHE COMPLETE {len(obs)} observations from {len(order)} episodes; xy valid {int(xm.sum())}',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('cmd',choices=['rephase','cache']);a.add_argument('--limit',type=int);a.add_argument('--out',type=Path)
    args=a.parse_args()
    if args.cmd=='rephase':rephase(args.limit)
    else:cache(args.out or CACHE,args.limit)
