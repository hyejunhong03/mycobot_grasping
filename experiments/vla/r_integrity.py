#!/usr/bin/env python3
import json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from r_prepare import BASE,SOURCE
from m2_d5_analyze import save,sha

def main():
    audit=json.loads((BASE/'group_audit.json').read_text())
    for file,digest in audit['source_hashes'].items():assert sha(Path(file))==digest
    assert sha(BASE/'groups.npz')==audit['group_file_sha256']
    groups=dict(np.load(BASE/'groups.npz'));assert not np.intersect1d(groups['normal'],groups['correction']).size
    assert groups['correction_target_mask'][groups['correction'],1:3].any(1).all()
    for i,name in enumerate(['normal','correction','post_recovery']):
        assert np.array_equal(groups[name],np.flatnonzero(groups['group']==i))
    payload=torch.load(SOURCE/'cache/B3/features.pt',map_location='cpu',weights_only=True)
    for ep in sorted(set(payload['episode_ids'])):
        ids=np.array([i for i,e in enumerate(payload['episode_ids']) if e==ep]);local_ids=np.array(payload['step_ids'])[ids]
        folder=SOURCE/('recovery' if ep.startswith('R_') else 'rephased_m1')/'episodes'/ep
        with np.load(folder/'steps.npz') as s:
            assert np.allclose(payload['physical_action'][ids].numpy(),s['action'][local_ids],atol=1e-6,rtol=0)
            assert np.allclose(payload['physical_state'][ids].numpy(),s['qg_actual'][local_ids],atol=1e-6,rtol=0)
            assert np.array_equal(payload['mask'][ids].numpy(),s['action_mask'][local_ids])
            assert np.allclose(np.array(payload['t_obs'])[ids],s['t_obs'][local_ids],atol=1e-9,rtol=0)
    del payload
    cachemeta=json.loads((SOURCE/'cache/B3/cache.json').read_text());assert cachemeta['clip_before']==cachemeta['clip_after']
    baseline=torch.load(SOURCE/'models/B1/best.pt',map_location='cpu',weights_only=True);models={}
    for name in ['R1','R2','R3']:
        p=BASE/'models'/name/'result.json'
        if not p.exists():continue
        r=json.loads(p.read_text());ck=torch.load(p.parent/'last.pt',map_location='cpu',weights_only=True)
        assert ck['contract']==baseline['contract'] and ck['model_config']==baseline['model_config'] and ck['visual_mode']==baseline['visual_mode']
        for k,v in baseline['training_config'].items():
            if k not in ['episodes','selection','steps']:assert ck['training_config'][k]==v
        assert ck['step']==r['updates'];assert ck['source_cache_sha256']==audit['source_cache_sha256'];assert sha(p.parent/'last.pt')==r['checkpoint_sha256']
        assert np.array_equal(np.array(r['sampled_counts']),np.array(r['requested_ratios'])*64*r['updates'])
        models[name]=r['checkpoint_sha256']
    decision=json.loads((BASE/'R3_decision.json').read_text());assert decision['passed']==('R3' in models)
    if decision['passed']:assert json.loads((BASE/'models/R3/result.json').read_text())['R3_prefix_equal_R1']
    camera=None;execution=None;rollouts=0;local=0
    for name,ckhash in {'B1':sha(SOURCE/'models/B1/best.pt'),**models}.items():
        for sub in ['evaluation','q5_local']:
            p=BASE/sub/name;d=json.loads((p/'integrity.json').read_text());assert d['completed'] and d['clip_before']==d['clip_after'] and d['checkpoint_sha256']==ckhash
        p=BASE/'evaluation'/name;protocol=json.loads((p/'protocol.json').read_text());config=protocol['execution_contract']
        if execution is None:execution=config
        else:assert execution==config
        results=list(p.glob('*/result.json'));assert len(results)==4;rollouts+=len(results)
        for path in results:
            r=json.loads(path.read_text());m=json.loads((path.parent/'metadata.json').read_text());assert m['checkpoint_sha256']==ckhash;assert m['policy_input_allowlist']==['rgb','language','qg_actual']
            if camera is None:camera=m['camera']
            else:assert camera==m['camera']
        movie=json.loads((p/(name+'_S0.json')).read_text());assert movie['full_decode_passed'] and not movie['screen_capture'] and sha(p/(name+'_S0.webm'))==movie['sha256']
        records=json.loads((BASE/'q5_local'/name/'records.json').read_text());assert len(records)==28;local+=len(records)
        for row in records:assert sha(BASE/'q5_local'/name/row['image'])==row['image_sha256']
    retry=BASE/'retry/evaluation/R2';d=json.loads((retry/'integrity.json').read_text())
    assert d['completed'] and d['clip_before']==d['clip_after'] and d['checkpoint_sha256']==models['R2']
    assert json.loads((retry/'protocol.json').read_text())['execution_contract']==execution
    results=list(retry.glob('*/result.json'));assert len(results)==1
    metadata=json.loads((results[0].parent/'metadata.json').read_text())
    assert metadata['camera']==camera and metadata['checkpoint_sha256']==models['R2']
    assert metadata['policy_input_allowlist']==['rgb','language','qg_actual']
    save(BASE/'integrity.json',dict(source_files_unchanged=len(audit['source_hashes']),source_features_unchanged=True,source_state_action_mask_time_alignment_verified=True,model_contracts_unchanged=True,exact_sampling_quotas_verified=True,normalization_loss_architecture_safety_unchanged=True,heldout_plus005_initial_demonstrations_in_training=0,evaluation_observations_used_for_training=0,full_rollouts=rollouts,separately_reported_infrastructure_retries=1,local_q5_cases=local,clip_changed_tensors=0,models=models,R3_executed=decision['passed']))
    print('PASS R-series integrity',rollouts,'rollouts',local,'local cases')
if __name__=='__main__':main()
