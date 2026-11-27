#!/usr/bin/env python3
"""Matched B0-B3 data intervention; normalization interventions are separate."""
import argparse,copy,csv,json,os,sys
from pathlib import Path
import numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_cache import run as cache_run
from m2_train import run as train_run
from vla.probe import sha256
BASE=ROOT/'experiments/vla/artifacts/b_series_20261118';A=ROOT/'experiments/vla/artifacts'


def dataset(name):
    cfg=yaml.safe_load((ROOT/'configs/vla/b_series.yaml').read_text());out=BASE/'datasets'/name
    if out.exists():return out
    out.mkdir(parents=True);(out/'episodes').mkdir()
    sources=[(BASE/'rephased_m1' if name in ['B1','B3'] else A/'m1_z20',cfg['training_episodes'])]
    if name in ['B2','B3']:sources.append((BASE/'recovery',[f'R_{i:02d}' for i in range(24)]))
    rows=[]
    for source,ids in sources:
        manifest={r['episode_id']:r for r in csv.DictReader((source/'manifest.csv').open())}
        for id in ids:
            r=manifest[id];path=source/'episodes'/id
            if id.startswith('R_'):
                m=json.loads((path/'metadata.json').read_text());c=m['recovery'];assert not (c['joint']==5 and c['delta_rad']==.005)
            os.symlink(path,out/'episodes'/id,target_is_directory=True)
            rows.append({k:r[k] for k in ['episode_id','steps_sha256','metadata_sha256','rgb_sequence_sha256']})
    with (out/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return out


def run(name):
    ck=torch.load(A/'m2_patch_matched/best.pt',map_location='cpu',weights_only=True)
    cache=BASE/'cache'/name;model=BASE/'models'/name
    if name in ['B1','B2','B3']:
        ds=dataset(name);ids=[r['episode_id'] for r in csv.DictReader((ds/'manifest.csv').open())]
        if not cache.exists():cache_run(ds,cache,episodes=ids,frozen_normalization=ck['contract']['normalization'])
    else:
        if not cache.exists():
            cache.mkdir(parents=True)
            payload=torch.load(BASE/'cache/B3/features.pt',map_location='cpu',weights_only=True)
            norm=payload['contract']['normalization'];old=copy.deepcopy(norm);std=np.array(norm['state']['std']);lo=np.array(ck['contract']['joint_lower']);hi=np.array(ck['contract']['joint_upper'])
            if name=='N_floor':std=np.maximum(std,.02)
            elif name=='N_joint':norm['state']['mean']=((hi+lo)/2).tolist();std=(hi-lo)/2
            elif name=='N_hybrid':std=np.maximum(std,.01*(hi-lo))
            else:raise ValueError(name)
            norm['state']['std']=std.tolist();norm['state_method']=name;norm['action_method']='unchanged_frozen_B0_train_mean_std';norm['base_state_normalization']=old['state']
            norm['action_std_floor']=norm.pop('std_floor')
            norm['state_scaling_spec']={
                'N_floor':dict(method='B0_mean_with_std_floor',floor_rad=.02),
                'N_joint':dict(method='joint_limit_midpoint_half_range',lower=lo.tolist(),upper=hi.tolist()),
                'N_hybrid':dict(method='B0_mean_with_joint_range_std_floor',range_fraction=.01,lower=lo.tolist(),upper=hi.tolist())}[name]
            x=payload['physical_state'].clone();x[:,:6]=(x[:,:6]-torch.tensor(norm['state']['mean']))/torch.tensor(std,dtype=x.dtype);payload['state']=x
            assert norm['action']==ck['contract']['normalization']['action']
            torch.save(payload,cache/'features.pt')
            meta=json.loads((BASE/'cache/B3/cache.json').read_text());meta.update(cache_sha256=sha256(cache/'features.pt'),contract=payload['contract'],normalization_intervention=name)
            (cache/'cache.json').write_text(json.dumps(meta,indent=2)+'\n')
    if not model.exists():train_run(cache,model,'patch')
    print('TRAIN COMPLETE '+name,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+');args=p.parse_args()
    for name in args.names:run(name)
