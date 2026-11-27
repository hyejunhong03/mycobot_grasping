#!/usr/bin/env python3
"""Verify and index existing B1+24 Recovery data without copying or relabelling it."""
import json,sys
from pathlib import Path
import numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_d5_analyze import save,sha
from vla.data.balanced import correction_targets
BASE=ROOT/'experiments/vla/artifacts/r_series_20261118';SOURCE=ROOT/'experiments/vla/artifacts/b_series_20261118'

def run():
    BASE.mkdir(exist_ok=True);cfg=yaml.safe_load((ROOT/'configs/vla/r_series.yaml').read_text())
    cache=SOURCE/'cache/B3/features.pt';meta=json.loads((SOURCE/'cache/B3/cache.json').read_text());assert sha(cache)==meta['cache_sha256']
    payload=torch.load(cache,map_location='cpu',weights_only=True);b1=torch.load(SOURCE/'models/B1/best.pt',map_location='cpu',weights_only=True)
    assert payload['contract']==b1['contract']
    n=len(payload['state']);group=np.full(n,-1,np.int8);target_mask=np.zeros((n,16),bool);audit=[];hashes={str(cache):sha(cache),str(SOURCE/'models/B1/best.pt'):sha(SOURCE/'models/B1/best.pt')}
    for ep in sorted(set(payload['episode_ids'])):
        indices=np.array([i for i,e in enumerate(payload['episode_ids']) if e==ep]);local=np.array(payload['step_ids'])[indices]
        path=SOURCE/('recovery' if ep.startswith('R_') else 'rephased_m1')/'episodes'/ep
        m=json.loads((path/'metadata.json').read_text());s=np.load(path/'steps.npz');assert m['success'] and m['mode']=='teacher'
        for file in ['steps.npz','metadata.json']:hashes[str(path/file)]=sha(path/file)
        assert np.allclose(payload['physical_action'][indices].numpy(),s['action'][local],atol=1e-6,rtol=0)
        assert np.allclose(payload['physical_state'][indices].numpy(),s['qg_actual'][local],atol=1e-6,rtol=0)
        assert np.array_equal(payload['mask'][indices].numpy(),s['action_mask'][local])
        assert np.allclose(np.array(payload['t_obs'])[indices],s['t_obs'][local],atol=1e-9,rtol=0)
        if not ep.startswith('R_'):group[indices]=0;continue
        p=json.loads((path/'recovery_plan.json').read_text());segment=p['segments'][0];assert segment['name']=='recover_to_nominal_path'
        c=m['recovery'];assert not (c['joint']==5 and c['delta_rad']==.005)
        start=m['recovery_start_sim']+segment['begin_s'];end=start+segment['duration_s']
        mask=correction_targets(s['qg_actual'][local],s['action'][local],s['action_time'][local],s['action_mask'][local],start,end,segment['seed'],segment['target'],cfg['correction']['min_joint_l2_progress_rad'])
        correction=mask[:,cfg['correction']['require_executable_horizon']].any(1)
        post=(s['t_obs'][local]>=end)&~correction
        group[indices[correction]]=1;group[indices[post]]=2;target_mask[indices]=mask
        assert correction.any();hashes[str(path/'recovery_plan.json')]=sha(path/'recovery_plan.json')
        audit.append(dict(episode=ep,case=c,start=start,end=end,correction=int(correction.sum()),post=int(post.sum()),excluded=int((~correction&~post).sum()),future_corrective_targets=int(mask[correction].sum()),correction_observations_before_start=int((correction&(s['t_obs'][local]<start)).sum())))
    groups=[np.flatnonzero(group==i) for i in range(3)];np.savez_compressed(BASE/'groups.npz',group=group,correction_target_mask=target_mask,**{name:g for name,g in zip(cfg['sampler']['groups'],groups)})
    save(BASE/'group_audit.json',dict(config=cfg,counts={name:len(g) for name,g in zip(cfg['sampler']['groups'],groups)},excluded=int((group<0).sum()),episodes=audit,source_hashes=hashes,source_cache_sha256=meta['cache_sha256'],group_file_sha256=sha(BASE/'groups.npz'),labels_modified=False,classification_inputs='Training metadata and future Desired only; never policy inputs',loss='Original full H=16 valid-target ACT loss unchanged; correction mask is evaluation only'))
    print('GROUPS',[(name,len(g)) for name,g in zip(cfg['sampler']['groups'],groups)],'excluded',int((group<0).sum()),flush=True)
if __name__=='__main__':run()
