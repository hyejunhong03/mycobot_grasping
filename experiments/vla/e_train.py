"""E-series: identical ACT/CVAE loss and 46 episodes, controlled training interventions."""
import argparse,copy,hashlib,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from e_common import config,sha,save,atomic_torch,learning_rate,augment
from vla.models.act import ACT,loss
from vla.checkpoint import contract_id
from m2_train import evaluate

@torch.inference_mode()
def reaction(model,ck,p):
    import ablation_inputs as ab
    ab.dev=str(next(model.parameters()).device)
    model.eval();pairs=ab.part1(model,ck,p,ab.episodes(p));ids=np.array(p['episode_ids'])
    ix=[int(np.flatnonzero(ids==s)[0]) for s in ab.SCENES];norm=ck['contract']['normalization']['action']
    state=p['state'][ix[0]][None].expand(3,-1);dev=next(model.parameters()).device
    y=model.predict(p['patch_features'][ix].to(dev),p['text_features'][ix].to(dev),state.to(dev)).cpu().numpy()
    y[...,:6]=y[...,:6]*np.array(norm['std'])+np.array(norm['mean'])
    j=np.degrees(y[:,-1,0]);teacher=np.degrees(p['physical_action'][ix,-1,0].numpy())
    return dict(rgb_swap_pairs=pairs,first_chunk_same_state=dict(scene_order=ab.SCENES,j1_deg=j.tolist(),teacher_j1_deg=teacher.tolist(),S2_minus_S0_deg=float(j[2]-j[0]),teacher_S2_minus_S0_deg=float(teacher[2]-teacher[0])),caveat='Offline mixed observations measure sensitivity, not independent causal effects or closed-loop adaptation')

@torch.inference_mode()
def xy_metrics(model,data,labels,mask,scale):
    model.eval();errors=[]
    for begin in range(0,len(mask),128):
        sl=slice(begin,begin+128)
        y=model(data['visual'][sl],data['text_features'][sl],data['state'][sl])['visual_xy']
        errors.append((y-labels[sl])[mask[sl]].abs()*scale*1000)
    error=torch.cat(errors)
    return dict(samples=len(error),mae_xy_mm=error.mean(0).cpu().tolist())

def run(name,stop_at=None):
    cfg=config();spec=cfg['variants'][name];base=ROOT/cfg['output'];prepared=json.loads((base/'prepared.json').read_text())
    assert prepared['config']==cfg
    cache=ROOT/cfg['source_cache'];digest=sha(cache/'features.pt');assert digest==prepared['source_cache_sha256']
    for f,key in [('xy_supervision.pt','xy_sha256'),('validation_R5.pt','validation_sha256')]:assert sha(base/f)==prepared[key]
    p=torch.load(cache/'features.pt',map_location='cpu',weights_only=True);tc=dict(p['config']['training']);tc['seed']=spec.get('seed',tc['seed']);dev='cuda' if torch.cuda.is_available() else 'cpu'
    random.seed(tc['seed']);np.random.seed(tc['seed']);torch.manual_seed(tc['seed']);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    mc=copy.deepcopy(p['config']['model'])
    if spec['aux_weight']:mc['visual_xy_aux']=True
    model=ACT(mc,'patch').to(dev);opt=torch.optim.AdamW(model.parameters(),lr=tc['learning_rate'],weight_decay=tc['weight_decay'])
    sampler=torch.Generator(device=dev).manual_seed(tc['seed']);aug=torch.Generator(device=dev).manual_seed(tc['seed']+2);torch.manual_seed(tc['seed']+1)
    data={k:p[k].to(dev) for k in ['state','action','mask','text_features']};data['visual']=p['patch_features'].to(dev);data['contract']=p['contract']
    val=torch.load(base/'validation_R5.pt',weights_only=True);validation={k:val[k].to(dev) for k in ['state','action','mask','text_features','visual']};validation['contract']=p['contract']
    xy=torch.load(base/'xy_supervision.pt',weights_only=True);xy={k:v.to(dev) for k,v in xy.items() if isinstance(v,torch.Tensor)}
    probe=torch.load(ROOT/'experiments/vla/artifacts/b_series_20261118/cache/B1/features.pt',weights_only=True)
    out=base/'models'/name;out.mkdir(parents=True,exist_ok=True)
    checkpoint_base=dict(model_config=mc,visual_mode='patch',contract=p['contract'],contract_sha256=contract_id(p['contract']),training_config=dict(tc,steps=cfg['updates'],learning_rate_schedule=cfg['lr_schedule']),source_cache_sha256=digest,experiment_config=cfg,intervention=spec)
    done=out/'complete.json'
    if done.exists():
        d=json.loads(done.read_text());assert d['config']==cfg and d['source_cache_sha256']==digest
        assert sha(out/'step_24000.pt')==d['checkpoint_sha256'];print('Already completed',name);return
    start=1;wall_offset=0.;chain='';best=float('inf')
    import os;source_files=['vla/models/act.py','experiments/vla/e_common.py','experiments/vla/e_train.py','experiments/vla/e_prepare.py',os.environ.get('E_CONFIG','configs/vla/e_series.yaml')]
    sources={f:sha(ROOT/f) for f in source_files}
    if (out/'resume.pt').exists():
        r=torch.load(out/'resume.pt',weights_only=True,map_location='cpu');assert r['experiment_config']==cfg and r['source_cache_sha256']==digest and r['source_hashes']==sources
        model.load_state_dict(r['state_dict']);opt.load_state_dict(r['optimizer']);sampler.set_state(r['sampler_state']);aug.set_state(r['aug_state'])
        torch.set_rng_state(r['cpu_rng'])
        if dev=='cuda':torch.cuda.set_rng_state_all(r['cuda_rng'])
        assert r['device']==dev,'Resume on same backend'
        start=r['step']+1;wall_offset=r['wall_s'];chain=r['batch_chain'];best=r['best_validation']
    elif (out/'training.jsonl').exists():raise RuntimeError('Partial run without resume checkpoint; preserve and inspect')
    for f in source_files:
        dest=out/'source_snapshot'/f;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes((ROOT/f).read_bytes())
    end=cfg['updates'] if stop_at is None else min(stop_at,cfg['updates']);beg=time.monotonic()
    for step in range(start,end+1):
        model.train();ix=torch.randint(len(data['state']),(tc['batch_size'],),device=dev,generator=sampler)
        chain=hashlib.sha256(chain.encode()+ix.cpu().numpy().tobytes()).hexdigest()
        lr=learning_rate(step,tc)
        for group in opt.param_groups:group['lr']=lr
        state,drop=augment(data['state'][ix],spec,aug);opt.zero_grad(set_to_none=True)
        output=model(data['visual'][ix],data['text_features'][ix],state,actions=data['action'][ix],action_mask=data['mask'][ix],state_token_mask=drop)
        losses=loss(output,data['action'][ix],data['mask'][ix],tc['gripper_weight'],tc['kl_weight'])
        aux=output['action'].new_zeros(())
        if spec['aux_weight']:
            valid=xy['mask'][ix]
            if valid.any():aux=(output['visual_xy'][valid]-xy['xy'][ix][valid]).square().mean()
        total=losses['total']+spec['aux_weight']*aux
        if not torch.isfinite(total):raise RuntimeError('Nonfinite loss')
        total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),tc['clip_grad_norm']);opt.step()
        if step%cfg['evaluate_every']==0 or step in cfg['checkpoints'] or step==end:
            train_metrics=evaluate(model,data);val_metrics=evaluate(model,validation);val_metrics['scope']='held-out R5 position; development validation only'
            react=reaction(model,checkpoint_base,probe)
            row=dict(step=step,wall_s=wall_offset+time.monotonic()-beg,lr=lr,train_z0=train_metrics,validation_z0=val_metrics,reaction=react,xy_loss=float(aux.detach()),batch_chain=chain)
            if spec['aux_weight']:
                row['xy_train']=xy_metrics(model,data,xy['xy'],xy['mask'],cfg['xy_scale_m'])
                row['xy_validation']=xy_metrics(model,validation,val['xy'].to(dev),val['xy_mask'].to(dev),cfg['xy_scale_m'])
            if name=='E1' and step==3000:
                c0=torch.load(ROOT/'experiments/vla/artifacts/m3_expand_20261123/models/C0/best.pt',weights_only=True)
                maxdiff=max(float((v.detach().cpu()-c0['state_dict'][k]).abs().max()) for k,v in model.state_dict().items())
                row['C0_prefix_max_abs_weight_difference']=maxdiff
                if maxdiff>1e-6:
                    save(out/'prefix_mismatch.json',row);raise RuntimeError('C0 prefix was not reproduced; do not interpret as matched continuation')
            ck=dict(**checkpoint_base,state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},step=step,metrics=row)
            if val_metrics['selection_loss']<best:best=val_metrics['selection_loss'];atomic_torch(out/'best_validation.pt',ck)
            if step in cfg['checkpoints']:atomic_torch(out/f'step_{step}.pt',ck)
            save(out/'metrics'/f'step_{step}.json',row)
            resume=dict(**ck,optimizer=opt.state_dict(),sampler_state=sampler.get_state(),aug_state=aug.get_state(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if dev=='cuda' else [],wall_s=row['wall_s'],batch_chain=chain,best_validation=best,device=dev,source_hashes=sources)
            atomic_torch(out/'resume.pt',resume)
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            first=react['first_chunk_same_state'];print(f'{name} {step}: train={train_metrics["selection_loss"]:.5f} R5={val_metrics["selection_loss"]:.5f} S2-S0={first["S2_minus_S0_deg"]:.3f}deg',flush=True)
    if end==cfg['updates']:
        save(done,dict(config=cfg,source_cache_sha256=digest,checkpoint_sha256=sha(out/f'step_{end}.pt'),steps=end,batch_chain=chain,wall_s=wall_offset+time.monotonic()-beg))

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('names',nargs='+',choices=list(config()['variants']));a.add_argument('--stop-at',type=int);args=a.parse_args()
    for n in args.names:run(n,args.stop_at)
