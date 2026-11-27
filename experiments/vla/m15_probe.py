#!/usr/bin/env python3
"""Frozen CLIP features -> validation-selected ridge heads -> one locked test pass."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from vla.probe import sha256,validate_splits,evaluate,fit_ridge,predict


def read(path):return json.loads(path.read_text())
def save(path,value):
    with path.open('x') as f:json.dump(value,f,indent=2,allow_nan=False)


def features(data,out,rows,cfg):
    import torch
    import transformers
    from transformers import CLIPVisionModelWithProjection
    from huggingface_hub import hf_hub_download
    torch.manual_seed(20261117);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    enc=cfg['encoder']
    model,info=CLIPVisionModelWithProjection.from_pretrained(enc['model_id'],revision=enc['revision'],
                                local_files_only=True,output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys'] or info['error_msgs']:raise RuntimeError('Incomplete CLIP checkpoint')
    model=model.float().to(device).eval().requires_grad_(False)
    def state_hashes():
        return {name:hashlib.sha256(str((v.dtype,tuple(v.shape))).encode()+v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                for name,v in model.state_dict().items()}
    before=state_hashes();mean=torch.tensor(enc['normalization_mean'],device=device)[None,:,None,None]
    std=torch.tensor(enc['normalization_std'],device=device)[None,:,None,None]
    globals_,patches=[],[];start=time.monotonic()
    with torch.inference_mode():
        for i in range(0,len(rows),enc['batch_size']):
            batch=[]
            for r in rows[i:i+enc['batch_size']]:
                bgr=cv2.imread(str(data/r['input224']))
                if bgr is None or bgr.shape!=(224,224,3):raise ValueError('Invalid CLIP input')
                batch.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB).transpose(2,0,1))
            x=torch.as_tensor(np.stack(batch),device=device,dtype=torch.float32)/255.
            result=model(pixel_values=(x-mean)/std)
            g=torch.nn.functional.normalize(result.image_embeds,dim=-1)
            p=result.last_hidden_state[:,1:,:]
            if g.shape[1]!=512 or p.shape[1:]!=(49,768):raise ValueError('CLIP feature shape mismatch')
            p=torch.nn.functional.normalize(p,dim=-1)
            globals_.append(g.cpu().numpy());patches.append(p.cpu().numpy())
            print(f'FEATURES {min(i+enc["batch_size"],len(rows))}/{len(rows)} on {device}',flush=True)
    after=state_hashes();changed=[k for k in before if before[k]!=after[k]]
    if changed or model.training or any(p.requires_grad for p in model.parameters()):raise RuntimeError('Frozen CLIP changed')
    np.savez(out/'features.npz',sample_ids=np.array([r['sample_id'] for r in rows]),
             global_features=np.concatenate(globals_),patch_features=np.concatenate(patches))
    weight=Path(hf_hub_download(enc['model_id'],'pytorch_model.bin',revision=enc['revision'],local_files_only=True))
    save(out/'feature_integrity.json',dict(model_id=enc['model_id'],revision=enc['revision'],checkpoint_sha256=sha256(weight),
         torch=torch.__version__,transformers=transformers.__version__,device=device,
         gpu=torch.cuda.get_device_name(0) if device=='cuda' else None,
         before=before,after=after,changed_clip_state_tensor_count=len(changed),
         requires_grad_count=0,eval_mode=True,feature_input_keys=['input224'],
         preprocessing='OpenCV square black pad -> bicubic 224 -> RGB /255 -> CLIP mean/std once',
         feature_contract=enc,elapsed_s=time.monotonic()-start,features_sha256=sha256(out/'features.npz')))


def run(data,out):
    out.mkdir(parents=True,exist_ok=False)
    cfg=read(data/'protocol.json');collection=read(data/'collection.json')
    if not collection['completed']:raise ValueError('Incomplete collection')
    # Lock source and inputs before extracting features or fitting heads.
    for name in ('experiments/vla/m15_probe.py','vla/probe.py'):
        dst=out/'source_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/name).read_bytes())
    rows=[json.loads(line) for line in (data/'samples.jsonl').read_text().splitlines()]
    if len(rows)!=480 or len({r['sample_id'] for r in rows})!=480:raise ValueError('Expected 480 distinct samples')
    for r in rows:
        for k in ('rgb','input224','mask'):
            if sha256(data/r[k])!=r[k+'_sha256']:raise ValueError('Image integrity mismatch')
    leakage=validate_splits(rows)
    save(out/'input_integrity.json',dict(samples=480,files_checked=1440,leakage_count=leakage,
         dataset_manifest_sha256=sha256(data/'samples.jsonl'),protocol_sha256=sha256(data/'protocol.json')))
    features(data,out,rows,cfg)
    f=np.load(out/'features.npz',allow_pickle=False)
    if list(f['sample_ids'])!=[r['sample_id'] for r in rows]:raise ValueError('Feature/sample order mismatch')
    matrices={'global':f['global_features'],'patch':f['patch_features'].reshape(len(rows),-1)/np.sqrt(49.)}
    indices={s:np.array([i for i,r in enumerate(rows) if r['split']==s]) for s in ('train','validation','test')}
    # Only train and validation labels are materialized before the checkpoint lock.
    tr,va=indices['train'],indices['validation']
    ytr=np.array([rows[i]['uv'] for i in tr]); yva=np.array([rows[i]['uv'] for i in va]);wva=np.array([rows[i]['object_width_px'] for i in va])
    selection={};models={}
    for name,x in matrices.items():
        trials=[];best=None
        for alpha in cfg['probe']['alphas']:
            model=fit_ridge(x[tr],ytr,alpha);m=evaluate(predict(model,x[va]),yva,wva)
            trials.append(dict(alpha=alpha,validation_pixel_mae=m['pixel_mae']))
            if best is None or m['pixel_mae']<best:
                best=m['pixel_mae'];models[name]=model
        np.savez(out/(name+'_probe.npz'),**models[name])
        selection[name]=dict(selected_alpha=float(models[name]['alpha']),validation_pixel_mae=best,
                             trainable_parameters=int(models[name]['coef'].size+2),trials=trials)
        print(f'SELECT {name}: alpha={float(models[name]["alpha"])} validation MAE={best:.4f}',flush=True)
    lock=dict(selection=selection,checkpoint_sha256={name:sha256(out/(name+'_probe.npz')) for name in matrices},
              features_sha256=sha256(out/'features.npz'),test_used_for_selection=False,
              split_counts={s:len(v) for s,v in indices.items()},test_position_ids=sorted({rows[i]['position_id'] for i in indices['test']}),
              protocol_sha256=sha256(data/'protocol.json'))
    save(out/'selection_locked_before_test.json',lock)
    # Test is evaluated exactly once after both heads and their hyperparameters are locked.
    te=indices['test'];truth=np.array([rows[i]['uv'] for i in te]);widths=np.array([rows[i]['object_width_px'] for i in te])
    results={};predictions={};subgroups={}
    for name,x in matrices.items():
        with np.load(out/(name+'_probe.npz')) as archive:model=dict(archive)
        predictions[name]=predict(model,x[te]);results[name]=evaluate(predictions[name],truth,widths)
        subgroups[name]={}
        for field in ('colour','region','size_m'):
            subgroups[name][field]={}
            for value in sorted({rows[i][field] for i in te}):
                mask=np.array([rows[i][field]==value for i in te])
                subgroups[name][field][str(value)]=evaluate(predictions[name][mask],truth[mask],widths[mask])
        subgroups[name]['object_width_bin']={}
        for label,mask in [('below_45px',widths<45),('45_to_below_60px',(widths>=45)&(widths<60)),('at_least_60px',widths>=60)]:
            if mask.any():subgroups[name]['object_width_bin'][label]=evaluate(predictions[name][mask],truth[mask],widths[mask])
    baseline=np.tile(ytr.mean(axis=0),(len(te),1));results['train_mean_baseline']=evaluate(baseline,truth,widths)
    improvement=(results['global']['pixel_mae']-results['patch']['pixel_mae'])/results['global']['pixel_mae'] if results['global']['pixel_mae'] else None
    # Pairwise feature diagnostic: only same colour/size pairs, comparing different positions.
    g=matrices['global'];cosine=[]
    for colour in cfg['collection']['colours']:
        for size in cfg['collection']['sizes_m']:
            ids=[i for i in te if rows[i]['colour']==colour and rows[i]['size_m']==size]
            for j,i in enumerate(ids):
                for k in ids[j+1:]:
                    cosine.append(dict(a=rows[i]['sample_id'],b=rows[k]['sample_id'],cosine=float(g[i]@g[k]),
                                       pixel_distance=float(np.linalg.norm(np.array(rows[i]['uv'])-rows[k]['uv']))))
    save(out/'embedding_similarity.json',cosine)
    for name,expected in lock['checkpoint_sha256'].items():
        if sha256(out/(name+'_probe.npz'))!=expected:raise ValueError('Head changed after test lock')
    if sha256(out/'features.npz')!=lock['features_sha256']:raise ValueError('Features changed during probe fitting')
    save(out/'test_predictions.json',[dict(sample_id=rows[i]['sample_id'],position_id=rows[i]['position_id'],
          family=rows[i]['family'],truth=truth[j].tolist(),width=float(widths[j]),
          global_prediction=predictions['global'][j].tolist(),patch_prediction=predictions['patch'][j].tolist()) for j,i in enumerate(te)])
    integrity=read(out/'feature_integrity.json')
    report=dict(completed=True,experiment='M1.5 Frozen CLIP spatial feature probe',date='2026-11-17',
         dataset=str(data),protocol=cfg,split_counts=lock['split_counts'],positions=80,
         test_sample_count=len(te),test_position_count=len({rows[i]['position_id'] for i in te}),
         test_position_family_count=len({rows[i]['family'] for i in te}),
         leakage_count=leakage,changed_clip_state_tensor_count=integrity['changed_clip_state_tensor_count'],
         invalid_prediction_count=0,test_evaluations=1,selection=selection,metrics=results,subgroups=subgroups,
         patch_improvement_fraction=improvement,patch_adoption_evidence=improvement is not None and improvement>=.2,
         physical_grasp_threshold_validated=False,
         recommendation='compare_patch_early' if improvement is not None and improvement>=.2 else 'global_if_absolute_and_tail_criteria_pass',
         test_lock_sha256=sha256(out/'selection_locked_before_test.json'),
         limitations=['Local reachable grid, fixed camera/background and one cube; no independent scene/background generalization.',
                     'Only four held-out spatial blocks (16 positions); 96 colour/size variants are correlated.',
                     'Both colours and all sizes occur in training; colour breakdown is not unseen-colour generalization.',
                     'Global/Patch dimensions differ; ridge heads have different parameter counts.',
                     'Static diagnostic objects and IK feasibility only; no new physical grasp trials.',
                     'This is a linear probe; no claim about all possible nonlinear decoders or closed-loop ACT success.'])
    save(out/'report.json',report)
    # Standard scientific artifact: error visualization; no effect on model selection.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for ax,name in zip(axes,('global','patch')):
        p=predictions[name];ax.scatter(truth[:,0],truth[:,1],s=14,label='GT',c='black')
        ax.quiver(truth[:,0],truth[:,1],p[:,0]-truth[:,0],p[:,1]-truth[:,1],angles='xy',scale_units='xy',scale=1,color='tab:red')
        ax.set_title(f'{name}: MAE {results[name]["pixel_mae"]:.2f}px');ax.set_xlabel('u (original image px)');ax.set_ylabel('v (original image px)');ax.invert_yaxis();ax.set_aspect('equal');ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(out/'heldout_errors.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(metrics=results,patch_improvement_fraction=improvement),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    run(args.data.resolve(),args.output.resolve())
