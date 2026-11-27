#!/usr/bin/env python3
"""Matched overfit training of Global or Patch ACT; all reported data are train."""
import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from vla.models.act import ACT
from vla.models.execution_loss import execution_weighted_loss as loss
from vla.checkpoint import contract_id
from vla.probe import sha256


@torch.no_grad()
def evaluate(model,data,batch_size=128,save_predictions=False):
    model.eval();errors=[];grips=[];normalized=[];predictions=[];mask=data['mask'];std=torch.tensor(data['contract']['normalization']['action']['std'],device=data['state'].device)
    for begin in range(0,len(mask),batch_size):
        sl=slice(begin,begin+batch_size)
        pred=model.predict(data['visual'][sl],data['text_features'][sl],data['state'][sl])
        diff=(pred-data['action'][sl])[mask[sl]];errors.append((diff[:,:6]*std).abs());grips.append(diff[:,6].abs());normalized.append(diff[:,:6].abs())
        if save_predictions:predictions.append(pred.cpu())
    arm=torch.cat(errors);g=torch.cat(grips)
    result=dict(arm_mae_rad=float(arm.mean()),arm_max_error_rad=float(arm.max()),arm_p95_error_rad=float(torch.quantile(arm.flatten(),.95)),
                gripper_mae=float(g.mean()),gripper_max_error=float(g.max()),
                selection_loss=float(torch.cat(normalized).mean()+g.mean()),z='zero',scope='same_training_episodes_no_generalization_claim')
    if save_predictions:result['predictions']=torch.cat(predictions)
    return result


def run(cache,out,mode,steps_override=None):
    out.mkdir(parents=True,exist_ok=False);meta=json.loads((cache/'cache.json').read_text())
    if sha256(cache/'features.pt')!=meta['cache_sha256']:raise ValueError('Feature cache changed')
    payload=torch.load(cache/'features.pt',map_location='cpu',weights_only=True)
    cfg=payload['config'];tc=cfg['training'];device='cuda' if torch.cuda.is_available() else 'cpu'
    assert device=='cuda','W1 local training requires CUDA; refusing slow CPU fallback'
    random.seed(tc['seed']);np.random.seed(tc['seed']);torch.manual_seed(tc['seed']);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model=ACT(cfg['model'],mode).to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=tc['learning_rate'],weight_decay=tc['weight_decay'])
    # Visual projections have different sizes: isolate sampling from initialization RNG.
    sampler=torch.Generator(device=device).manual_seed(tc['seed'])
    torch.manual_seed(tc['seed']+1)
    import hashlib
    batch_digest=hashlib.sha256()
    data={k:payload[k].to(device) for k in ('state','action','mask','text_features')}
    data['visual']=payload[mode+'_features'].to(device);data['contract']=payload['contract']
    assert steps_override is None and tc['steps']==3000 and mode=='patch'
    steps=tc['steps'];best=float('inf');start=time.monotonic();history=[]
    for source in ['experiments/vla/w1_train.py','vla/models/execution_loss.py','vla/models/act.py','vla/models/clip_encoder.py','vla/checkpoint.py','experiments/vla/m2_train.py','configs/vla/m2.yaml']:
        dst=out/'source_snapshot'/source;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/source).read_bytes())
    for step in range(1,steps+1):
        model.train();ix=torch.randint(len(data['state']),(tc['batch_size'],),device=device,generator=sampler)
        batch_digest.update(ix.cpu().numpy().tobytes())
        lr=tc['min_learning_rate']+(tc['learning_rate']-tc['min_learning_rate'])*.5*(1+math.cos(math.pi*(step-1)/steps))
        for group in optimizer.param_groups:group['lr']=lr
        optimizer.zero_grad(set_to_none=True)
        output=model(data['visual'][ix],data['text_features'][ix],data['state'][ix],actions=data['action'][ix],action_mask=data['mask'][ix])
        values=loss(output,data['action'][ix],data['mask'][ix],tc['gripper_weight'],tc['kl_weight'])
        if not torch.isfinite(values['total']):raise RuntimeError('Nonfinite training loss')
        values['total'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),tc['clip_grad_norm']);optimizer.step()
        if step==1 or step%tc['evaluate_every']==0 or step==steps:
            metrics=evaluate(model,data);row=dict(step=step,wall_s=time.monotonic()-start,lr=lr,train={k:float(v.detach()) for k,v in values.items()},z0=metrics)
            history.append(row)
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(f'{mode} step={step} z0 arm={metrics["arm_mae_rad"]:.5f}rad g={metrics["gripper_mae"]:.5f} KL={row["train"]["kl"]:.5f} wall={row["wall_s"]:.1f}s',flush=True)
            if step==steps:
                best=metrics['selection_loss']
                checkpoint=dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},model_config=cfg['model'],visual_mode=mode,
                    contract=payload['contract'],contract_sha256=contract_id(payload['contract']),training_config=tc,
                    source_cache_sha256=meta['cache_sha256'],step=step,metrics=metrics,experiment_config=cfg,
                    sampler_seed=tc['seed'],posterior_noise_seed=tc['seed']+1,loss_spec=dict(kind='valid_target_normalized_weighted_L1',indices=[1,2],weight=4.,other_weight=1.,kl_unchanged=True),selection='fixed_final_3000',episode_ids=payload['episode_ids'],step_ids=payload['step_ids'],t_obs=payload['t_obs'])
                torch.save(checkpoint,out/'best.pt')
    best_ckpt=torch.load(out/'best.pt',map_location=device,weights_only=True);model.load_state_dict(best_ckpt['state_dict']);metrics=evaluate(model,data,save_predictions=True)
    predictions=metrics.pop('predictions');torch.save(dict(normalized_predictions=predictions,episode_ids=payload['episode_ids'],step_ids=payload['step_ids']),out/'offline_predictions.pt')
    result=dict(visual_mode=mode,best_step=best_ckpt['step'],steps=steps,samples=len(data['state']),episodes=tc['episodes'],
                trainable_parameters=sum(p.numel() for p in model.parameters()),wall_s=time.monotonic()-start,metrics=metrics,
                offline_gate_passed=metrics['arm_mae_rad']<=cfg['offline_gate']['arm_mae_rad_max'] and metrics['gripper_mae']<=cfg['offline_gate']['gripper_mae_max'],
                checkpoint_sha256=sha256(out/'best.pt'),source_cache_sha256=meta['cache_sha256'],scope='M2 overfit, not held-out performance')
    result.update(minibatch_sequence_sha256=batch_digest.hexdigest(),sampler_seed=tc['seed'],posterior_noise_seed=tc['seed']+1)
    baseline=json.loads((cache.parents[1]/'models/B1/result.json').read_text())
    assert result['minibatch_sequence_sha256']==baseline['minibatch_sequence_sha256'],'B1 sampling mismatch'
    result['B1_minibatch_sequence_equal']=True
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--visual-mode',choices=['global','patch'],required=True);p.add_argument('--steps',type=int);a=p.parse_args();run(a.cache.resolve(),a.output.resolve(),a.visual_mode,a.steps)
