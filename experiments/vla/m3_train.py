#!/usr/bin/env python3
"""Plan step 3: rephase the M3 Teacher episodes, build datasets, cache CLIP features, train.

Rephasing is the B1 procedure unchanged (b1_rephase.onset_and_frame + make_steps/desired):
observations start at the actual approach onset. Normalization is frozen to the B0/B1
constants so the only intervention is the data (and, for C1, state noise).

  C0  B1's 6 rephased M1 episodes + all accepted M3 episodes; B1 recipe (from scratch, seed,
      3000 updates, frozen normalization)
  C1  C0 data + Gaussian noise on the normalized joint state during training only
      (std 0.1 per joint and an extra 0.5 on q5), against the state shortcut in
      ABLATION_RESULTS.md. Inference is unchanged.

    python3 experiments/vla/m3_train.py rephase
    python3 experiments/vla/m3_train.py train C0 C1
"""
import argparse,csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from b1_rephase import onset_and_frame
from vla.data.alignment import make_steps,desired
from m2_d5_analyze import sha,save

A=ROOT/'experiments/vla/artifacts';M3=A/'m3_expand_20261123';B=A/'b_series_20261118'
NOISE={'C1':dict(all=0.1,q5_extra=0.5)}


def rgb_digest(path):
    d=hashlib.sha256()
    for p in sorted((path/'rgb').glob('*.png')):d.update(bytes.fromhex(sha(p)))
    return d.hexdigest()


def rephase():
    plan=yaml.safe_load((ROOT/'configs/vla/b_series.yaml').read_text());m1=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    prog=json.loads((M3/'progress.json').read_text());out=M3/'rephased';(out/'episodes').mkdir(parents=True,exist_ok=True);rows=[];audit=[]
    for e in prog['episodes']:
        name=e['name'];p=M3/'episodes'/name;dest=out/'episodes'/name
        if (dest/'steps.npz').exists():
            rows.append(dict(episode_id=name,steps_sha256=sha(dest/'steps.npz'),metadata_sha256=sha(dest/'metadata.json'),rgb_sequence_sha256=rgb_digest(p)));continue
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
        rows.append(dict(episode_id=name,steps_sha256=sha(dest/'steps.npz'),metadata_sha256=sha(dest/'metadata.json'),rgb_sequence_sha256=rgb_digest(p)))
        audit.append(dict(episode=name,steps=len(steps['t_obs']),**al));print('rephased',name,len(steps['t_obs']),flush=True)
    with (out/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    save(out/'rephase_audit.json',dict(episodes=audit,procedure='b1_rephase.onset_and_frame unchanged'))


def dataset(name):
    out=M3/'datasets'/name
    if out.exists():return out
    (out/'episodes').mkdir(parents=True);rows=[]
    b1={r['episode_id']:r for r in csv.DictReader((B/'datasets/B1/manifest.csv').open())}
    for id,r in b1.items():os.symlink((B/'datasets/B1/episodes'/id).resolve(),out/'episodes'/id,target_is_directory=True);rows.append(r)
    for r in csv.DictReader((M3/'rephased/manifest.csv').open()):
        os.symlink(M3/'rephased/episodes'/r['episode_id'],out/'episodes'/r['episode_id'],target_is_directory=True);rows.append(r)
    with (out/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return out


def train(name):
    from m2_cache import run as cache_run
    import m2_train
    cache=M3/'cache/C';model=M3/'models'/name
    if not cache.exists():
        ds=dataset('C');ids=[r['episode_id'] for r in csv.DictReader((ds/'manifest.csv').open())]
        ck=torch.load(A/'m2_patch_matched/best.pt',map_location='cpu',weights_only=True)
        cache_run(ds,cache,episodes=ids,frozen_normalization=ck['contract']['normalization'])
    if name in NOISE:
        from vla.models import act
        cfg=NOISE[name];original=act.ACT.forward
        def noisy(self,visual,text,state,**kw):
            if self.training:
                s=torch.full_like(state,cfg['all']);s[:,4]=(cfg['all']**2+cfg['q5_extra']**2)**.5;s[:,6]=0
                state=state+torch.randn_like(state)*s
            return original(self,visual,text,state,**kw)
        act.ACT.forward=noisy;m2_train.ACT.forward=noisy
    if not model.exists():m2_train.run(cache,model,'patch')
    if name in NOISE:save(model/'augmentation.json',dict(state_noise_normalized=NOISE[name],applied='training forward only'))
    print('TRAIN COMPLETE',name,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cmd',choices=['rephase','train']);p.add_argument('names',nargs='*');a=p.parse_args()
    if a.cmd=='rephase':rephase()
    else:
        for n in a.names:train(n)
