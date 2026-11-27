#!/usr/bin/env python3
"""Fail closed on source edits, held-out contamination, normalization or label drift."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_d5_analyze import save,sha
from vla.data.alignment import desired
BASE=ROOT/'experiments/vla/artifacts/b_series_20261118';A=ROOT/'experiments/vla/artifacts'

def run(data_only=False):
    baseline=torch.load(A/'m2_patch_matched/best.pt',map_location='cpu',weights_only=True)
    assert sha(A/'m2_patch_matched/best.pt')=='8f457e836762ad74cdbf2878c983bfcfd6ee0d80e504e331e9e44060817716a5'
    audit=json.loads((BASE/'rephased_m1/rephase_audit.json').read_text())
    for p,h in audit['source_hashes'].items():assert sha(ROOT/p)==h
    for row in csv.DictReader((A/'m1_z20/manifest.csv').open()):
        digest=hashlib.sha256()
        for image in sorted((A/'m1_z20'/row['path']/'rgb').glob('*.png')):digest.update(bytes.fromhex(sha(image)))
        assert digest.hexdigest()==row['rgb_sequence_sha256']
    robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());episodes=[];correction_samples=0;recovery_cache_samples=0
    rows=list(csv.DictReader((BASE/'recovery/manifest.csv').open()));assert len(rows)==24
    for row in rows:
        p=BASE/'recovery/episodes'/row['episode_id'];meta=json.loads((p/'metadata.json').read_text());a=np.load(p/'steps.npz');signals=dict(np.load(p/'signals.npz'))
        assert meta['success'] and meta['mode']=='teacher'
        for file,key in [('steps.npz','steps_sha256'),('metadata.json','metadata_sha256'),('signals.npz','signals_sha256')]:assert sha(p/file)==row[key]
        c=meta['recovery'];assert not (c['joint']==5 and c['delta_rad']==.005)
        assert np.all(a['t_obs']<=a['t_decision']) and np.all(a['image_received_sim']<=a['t_decision'])
        assert np.allclose(a['action_time'],a['t_obs'][:,None]+np.arange(1,17)*.1,atol=1e-10,rtol=0)
        labels,valid,_=desired(signals,a['action_time'],robot,.06);valid&=a['action_time']<=meta['end_sim']
        assert np.array_equal(valid,a['action_mask']) and np.allclose(labels[valid],a['action'][valid],atol=1e-10,rtol=0)
        included=a['action_mask'].any(1);recovery_cache_samples+=int(included.sum())
        correction_samples+=int((included&(a['t_obs']>=meta['ready_sim'])&(a['t_obs']<meta['recovery_start_sim']+.8)).sum())
        episodes.append(dict(id=row['episode_id'],case=c,steps=len(a['t_obs']),plan_sha256=sha(p/'recovery_plan.json')))
    models={}
    for name in ([] if data_only else ['B1','B2','B3','N_floor','N_joint','N_hybrid']):
        p=BASE/'models'/name/'best.pt';ck=torch.load(p,map_location='cpu',weights_only=True);norm=ck['contract']['normalization']
        assert ck['model_config']==baseline['model_config'] and ck['visual_mode']==baseline['visual_mode']
        assert norm['action']==baseline['contract']['normalization']['action']
        if name.startswith('B'):assert norm==baseline['contract']['normalization']
        for k,v in baseline['training_config'].items():
            if k!='episodes':assert ck['training_config'][k]==v
        cache=json.loads((BASE/'cache'/name/'cache.json').read_text());assert cache['clip_before']==cache['clip_after']
        assert sha(BASE/'cache'/name/'features.pt')==cache['cache_sha256']==ck['source_cache_sha256']
        models[name]=dict(checkpoint_sha256=sha(p),normalization=norm,architecture_identical=True,loss_and_optimization_identical=True)
    if not data_only:
        for name in ['B0',*models]:
            evidence=json.loads((BASE/'evaluation'/name/'integrity.json').read_text());assert evidence['completed'] and evidence['clip_before']==evidence['clip_after']
            checkpoint=A/'m2_patch_matched/best.pt' if name=='B0' else BASE/'models'/name/'best.pt'
            assert evidence['checkpoint_sha256']==sha(checkpoint)
    save(BASE/('dataset_integrity.json' if data_only else 'integrity.json'),dict(original_sources_unchanged=len(audit['source_hashes']),original_rgb_sequences_unchanged=30,original_baseline_unchanged=True,recovery_episodes=episodes,held_out_q5_plus005_in_training=0,causal_labels_passed=True,models=models))
    if (BASE/'cache/B3/cache.json').exists():
        n=json.loads((BASE/'cache/B3/cache.json').read_text())['samples'];base=json.loads((BASE/'cache/B1/cache.json').read_text())['samples'];assert n==base+recovery_cache_samples
        save(BASE/'sampling_audit.json',dict(successful_recovery_episodes=24,recovery_cache_observations=recovery_cache_samples,correction_window_observations=correction_samples,B3_original_observations=base,B3_total_training_observations=n,B3_original_sampling_fraction=base/n,B3_correction_sampling_fraction=correction_samples/n,training_updates=3000,batch_size=64,expected_original_draws_in_B1=3000*64,expected_original_draws_in_B3=3000*64*base/n,note='Uniform observation sampling; all-padding rows excluded. An exposure imbalance, not proof of a unique failure cause.'))
    print('PASS originals, 24 recoveries, model contracts checked: '+str(len(models)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data-only',action='store_true');run(parser.parse_args().data_only)
