#!/usr/bin/env python3
"""Cache frozen Global/Patch/text features once for a matched M2 comparison."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
import yaml
from vla.data.dataset import EpisodeSamples
from vla.models.clip_encoder import FrozenCLIP
from vla.probe import sha256


def run(dataset,output,episodes=None,frozen_normalization=None):
    output.mkdir(parents=True,exist_ok=False)
    config=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text())
    if episodes is not None:config['training']['episodes']=list(episodes)
    camera=yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text())
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    clip=FrozenCLIP(config['clip']).to(device);before=clip.state_hashes()
    with (dataset/'manifest.csv').open() as f:manifest={r['episode_id']:r for r in csv.DictReader(f)}
    language_cache={};obs=[];actions=[];masks=[];glob=[];patch=[];text=[];ids=[];step_ids=[];t_obs=[];provenance={};zero_valid=0
    for episode in config['training']['episodes']:
        path=dataset/'episodes'/episode;row=manifest[episode]
        for key,name in [('steps_sha256','steps.npz'),('metadata_sha256','metadata.json')]:
            if sha256(path/name)!=row[key]:raise ValueError('Dataset integrity mismatch')
        rgb_hash=hashlib.sha256()
        for p in sorted((path/'rgb').glob('*.png')):rgb_hash.update(bytes.fromhex(sha256(p)))
        if rgb_hash.hexdigest()!=row['rgb_sequence_sha256']:raise ValueError('RGB integrity mismatch')
        meta=json.loads((path/'metadata.json').read_text())
        if meta['camera']!=camera or meta['split']!='train':raise ValueError('Wrong camera or split')
        ds=EpisodeSamples(path);times=np.load(path/'steps.npz')['t_obs']
        language=meta['language']
        if language not in language_cache:language_cache[language]=clip.texts([language]).cpu()
        batch=[];local_indices=[]
        def flush():
            if not batch:return
            feature=clip.images(torch.from_numpy(np.stack([x['rgb'] for x in batch])))
            glob.append(feature['global'].cpu());patch.append(feature['patch'].cpu())
            text.append(language_cache[language].expand(len(batch),-1))
            obs.extend(x['qg_actual'] for x in batch);actions.extend(x['action'] for x in batch);masks.extend(x['action_mask'] for x in batch)
            ids.extend([episode]*len(batch));step_ids.extend(local_indices);t_obs.extend(float(times[i]) for i in local_indices)
            batch.clear();local_indices.clear()
        for i in range(len(ds)):
            item=ds[i]
            if not item['action_mask'].any():zero_valid+=1;continue
            batch.append(item);local_indices.append(i)
            if len(batch)==32:flush()
        flush();provenance[episode]={k:row[k] for k in ('steps_sha256','metadata_sha256','rgb_sequence_sha256')}
        print(f'CACHE {episode}: accumulated {len(obs)} observations',flush=True)
    obs=np.asarray(obs);actions=np.asarray(actions);mask=np.asarray(masks)
    floor=config['training']['normalization_std_floor']
    norm={}
    for name,values in [('state',obs[:,:6]),('action',actions[mask][:,:6])]:
        norm[name]=dict(mean=values.mean(0).tolist(),std=np.maximum(values.std(0),floor).tolist())
    norm.update(source_episodes=config['training']['episodes'],source_split='train',std_floor=floor,gripper='unchanged')
    if frozen_normalization is not None:
        import copy
        norm=copy.deepcopy(frozen_normalization)
    physical_obs=obs.copy();physical_actions=actions.copy()
    obs[:,:6]=(obs[:,:6]-norm['state']['mean'])/norm['state']['std']
    actions[...,:6]=(actions[...,:6]-norm['action']['mean'])/norm['action']['std'];actions[~mask]=0
    after=clip.state_hashes()
    if before!=after:raise RuntimeError('Frozen CLIP state changed')
    contract=dict(schema_version=1,camera=camera,clip=config['clip'],joint_names=robot['arm']['joints'],
                  joint_lower=robot['arm']['lower'],joint_upper=robot['arm']['upper'],unit='absolute_joint_positions_rad_plus_g',
                  gripper=robot['gripper'],timing=robot['timing'],normalization=norm)
    payload=dict(global_features=torch.cat(glob),patch_features=torch.cat(patch),text_features=torch.cat(text),
                 state=torch.from_numpy(obs),action=torch.from_numpy(actions),mask=torch.from_numpy(mask),
                 physical_state=torch.from_numpy(physical_obs),physical_action=torch.from_numpy(physical_actions),
                 episode_ids=ids,step_ids=step_ids,t_obs=t_obs,contract=contract,config=config)
    torch.save(payload,output/'features.pt')
    (output/'cache.json').write_text(json.dumps(dict(samples=len(obs),excluded_all_padding=zero_valid,
       source_dataset=str(dataset),source_manifest_sha256=sha256(dataset/'manifest.csv'),source_hashes=provenance,
       input_allowlist=['rgb','language','qg_actual'],policy_inputs_exclude=['episode_id','t_obs','goal_id','object_ground_truth'],
       clip_before=before,clip_after=after,changed_clip_tensors=0,cache_sha256=sha256(output/'features.pt'),
       contract=contract,config=config),indent=2)+'\n')
    for source in ['vla/models/clip_encoder.py','vla/models/act.py','vla/checkpoint.py','experiments/vla/m2_cache.py','configs/vla/m2.yaml']:
        dst=output/'source_snapshot'/source;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/source).read_bytes())
    print('CACHE COMPLETE',len(obs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.dataset.resolve(),a.output.resolve())
