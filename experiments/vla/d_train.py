#!/usr/bin/env python3
"""P1-2: E4 recipe on more data (cache C + first N D episodes). e_train.py itself is unchanged.

Differences from e_train.py (all forced by data size, not by the recipe):
  * patch features live in CPU RAM as fp16; each batch is moved to the GPU (12 GB limit)
  * the batch sampler runs on a CPU generator (indices index the CPU tensor), so D46 would not
    bit-reproduce E4 even with the same seed
  * updates = epochs x samples / batch (E4 = 110 epochs), rounded up to round_updates_to
  * train-set z0 metrics on a fixed 4096-sample subset; evaluation every evaluate_every updates
  * an EMA copy of the weights is kept and saved next to each checkpoint (step_N_ema.pt)
Same as E4: ACT/CVAE loss, visual xy aux 0.1, state-token dropout 0.3, frozen normalization
(contract unchanged), LR schedule, R5 offline validation, RGB-swap reaction probe.

    E_CONFIG=configs/vla/d_series.yaml python3 experiments/vla/d_train.py D100_s42
"""
import argparse,copy,hashlib,json,os,random,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('E_CONFIG','configs/vla/d_series.yaml')
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from e_common import config,sha,save,atomic_torch,learning_rate,augment
from e_train import reaction
from m2_train import evaluate
from vla.models.act import ACT,loss
from vla.checkpoint import contract_id
SOURCES=['vla/models/act.py','experiments/vla/e_common.py','experiments/vla/d_train.py','experiments/vla/d_cache.py',os.environ['E_CONFIG']]


def load_data(cfg,n_d,n_p=0):
    c=torch.load(ROOT/cfg['base_cache']/'features.pt',map_location='cpu',weights_only=True)
    cm=json.loads((ROOT/cfg['base_cache']/'cache.json').read_text());dm=json.loads((ROOT/cfg['d_cache']/'cache.json').read_text())
    bx=torch.load(ROOT/cfg['base_xy'],weights_only=True);assert bx['source_cache_sha256']==cm['cache_sha256']
    d=torch.load(ROOT/cfg['d_cache']/'features.pt',map_location='cpu',weights_only=True,mmap=True)
    assert d['contract']==c['contract'],'D cache must use the frozen cache-C contract'
    assert dm['xy']['center_m']==cfg['xy_center_m'] and dm['xy']['scale_m']==cfg['xy_scale_m']
    names=list(dict.fromkeys(d['episode_ids']));assert len(names)>=n_d,f'D cache has {len(names)} episodes < {n_d}'
    keep=set(names[:n_d]);sel=torch.tensor([e in keep for e in d['episode_ids']])
    data=dict(visual=torch.cat([c['patch_features'].half(),d['patch_features'][sel]]),
              text_features=torch.cat([c['text_features'],d['text_features'][sel]]),
              state=torch.cat([c['state'],d['state'][sel]]),action=torch.cat([c['action'],d['action'][sel]]),mask=torch.cat([c['mask'],d['mask'][sel]]),
              xy=torch.cat([bx['xy'],d['xy'][sel]]),xy_mask=torch.cat([bx['mask'],d['xy_mask'][sel]]))
    episodes=list(dict.fromkeys(c['episode_ids']))+names[:n_d]
    info=dict(base_cache_sha256=cm['cache_sha256'],d_cache_sha256=dm['cache_sha256'],base_samples=len(c['state']),d_samples=int(sel.sum()),
              samples=len(data['state']),episodes=len(episodes),d_episodes=names[:n_d])
    if n_p:   # P2: recovery episodes (detour actions already masked in the cache)
        pm=json.loads((ROOT/cfg['p_cache']/'cache.json').read_text());p=torch.load(ROOT/cfg['p_cache']/'features.pt',map_location='cpu',weights_only=True,mmap=True)
        assert p['contract']==c['contract'] and pm['xy']['center_m']==cfg['xy_center_m'] and pm['xy']['scale_m']==cfg['xy_scale_m']
        pn=list(dict.fromkeys(p['episode_ids']));assert len(pn)>=n_p,f'P cache has {len(pn)} episodes < {n_p}'
        pk=set(pn[:n_p]);ps=torch.tensor([e in pk for e in p['episode_ids']])
        for k,src in [('visual','patch_features'),('text_features','text_features'),('state','state'),('action','action'),('mask','mask'),('xy','xy'),('xy_mask','xy_mask')]:
            data[k]=torch.cat([data[k],p[src][ps]])
        episodes+=pn[:n_p];info.update(p_cache_sha256=pm['cache_sha256'],p_samples=int(ps.sum()),samples=len(data['state']),episodes=len(episodes),p_episodes=pn[:n_p])
    return data,c['contract'],c['config'],info


def run(name,stop_at=None):
    cfg=config();spec=cfg['variants'][name];base=ROOT/cfg['output'];out=base/'models'/name;dev='cuda' if torch.cuda.is_available() else 'cpu'
    data,contract,cache_cfg,info=load_data(cfg,spec['d_episodes'],spec.get('p_episodes',0))
    tc=dict(cache_cfg['training']);tc['seed']=spec['seed'];B=tc['batch_size'];N=info['samples']
    r=cfg['round_updates_to'];updates=-(-int(np.ceil(cfg['epochs']*N/B))//r)*r
    marks=sorted({int(round(updates*f/r))*r for f in cfg['checkpoint_fractions']})
    random.seed(tc['seed']);np.random.seed(tc['seed']);torch.manual_seed(tc['seed']);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    mc=copy.deepcopy(cache_cfg['model']);mc['visual_xy_aux']=bool(spec['aux_weight'])
    model=ACT(mc,'patch').to(dev);opt=torch.optim.AdamW(model.parameters(),lr=tc['learning_rate'],weight_decay=tc['weight_decay'])
    ema={k:v.detach().clone() for k,v in model.state_dict().items()}
    sampler=torch.Generator().manual_seed(tc['seed']);aug=torch.Generator(device=dev).manual_seed(tc['seed']+2);torch.manual_seed(tc['seed']+1)
    gpu={k:data[k].to(dev) for k in ['state','action','mask','text_features','xy','xy_mask']};visual=data['visual']
    sub=torch.randperm(N,generator=torch.Generator().manual_seed(0))[:cfg['train_eval_samples']].sort().values
    train_eval={k:gpu[k][sub.to(dev)] for k in ['state','action','mask','text_features']};train_eval['visual']=visual[sub].float().to(dev);train_eval['contract']=contract
    val=torch.load(ROOT/cfg['validation'],weights_only=True);assert val['contract']==contract
    validation={k:val[k].to(dev) for k in ['state','action','mask','text_features','visual']};validation['contract']=contract
    probe=torch.load(ROOT/'experiments/vla/artifacts/b_series_20261118/cache/B1/features.pt',weights_only=True)
    checkpoint_base=dict(model_config=mc,visual_mode='patch',contract=contract,contract_sha256=contract_id(contract),
                         training_config=dict(tc,steps=updates,learning_rate_schedule=cfg['lr_schedule']),experiment_config=cfg,intervention=spec,data=info)
    done=out/'complete.json'
    if done.exists():print('Already completed',name);return
    out.mkdir(parents=True,exist_ok=True);sources={f:sha(ROOT/f) for f in SOURCES};start=1;wall0=0.;chain='';best=float('inf')
    if (out/'resume.pt').exists():
        rs=torch.load(out/'resume.pt',weights_only=True,map_location='cpu')
        assert rs['experiment_config']==cfg and rs['source_hashes']==sources and rs['data']==info and rs['device']==dev,'resume mismatch'
        model.load_state_dict(rs['state_dict']);opt.load_state_dict(rs['optimizer']);ema={k:v.to(dev) for k,v in rs['ema'].items()}
        sampler.set_state(rs['sampler_state']);aug.set_state(rs['aug_state']);torch.set_rng_state(rs['cpu_rng'])
        if dev=='cuda':torch.cuda.set_rng_state_all(rs['cuda_rng'])
        start=rs['step']+1;wall0=rs['wall_s'];chain=rs['batch_chain'];best=rs['best_validation']
    elif (out/'training.jsonl').exists():raise RuntimeError('Partial run without resume checkpoint; preserve and inspect')
    for f in SOURCES:
        dst=out/'source_snapshot'/f;dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():dst.write_bytes((ROOT/f).read_bytes())
    save(out/'plan.json',dict(updates=updates,checkpoints=marks,epochs=cfg['epochs'],batch=B,**info))
    end=updates if stop_at is None else min(stop_at,updates);beg=time.monotonic()
    print(f'{name}: {info["episodes"]} episodes, {N} obs -> {updates} updates (checkpoints {marks})',flush=True)
    for step in range(start,end+1):
        model.train();ix=torch.randint(N,(B,),generator=sampler);chain=hashlib.sha256(chain.encode()+ix.numpy().tobytes()).hexdigest()
        ixd=ix.to(dev);v=visual[ix].to(dev,non_blocking=True).float()
        lr=learning_rate(step,tc)
        for g in opt.param_groups:g['lr']=lr
        state,drop=augment(gpu['state'][ixd],spec,aug);opt.zero_grad(set_to_none=True)
        output=model(v,gpu['text_features'][ixd],state,actions=gpu['action'][ixd],action_mask=gpu['mask'][ixd],state_token_mask=drop)
        losses=loss(output,gpu['action'][ixd],gpu['mask'][ixd],tc['gripper_weight'],tc['kl_weight']);aux=output['action'].new_zeros(())
        if spec['aux_weight']:
            valid=gpu['xy_mask'][ixd]
            if valid.any():aux=(output['visual_xy'][valid]-gpu['xy'][ixd][valid]).square().mean()
        total=losses['total']+spec['aux_weight']*aux
        if not torch.isfinite(total):raise RuntimeError('Nonfinite loss')
        total.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),tc['clip_grad_norm']);opt.step()
        with torch.no_grad():
            for k,p in model.state_dict().items():
                if p.dtype.is_floating_point:ema[k].mul_(cfg['ema_decay']).add_(p,alpha=1-cfg['ema_decay'])
                else:ema[k].copy_(p)
        if step%cfg['evaluate_every']==0 or step in marks or step==end:
            tm=evaluate(model,train_eval);vm=evaluate(model,validation);vm['scope']='held-out R5 position; development validation only'
            row=dict(step=step,wall_s=wall0+time.monotonic()-beg,lr=lr,train_z0_subset=tm,validation_z0=vm,reaction=reaction(model,checkpoint_base,probe),xy_loss=float(aux.detach()),batch_chain=chain)
            sd={k:t.detach().cpu().clone() for k,t in model.state_dict().items()};ck=dict(**checkpoint_base,state_dict=sd,step=step,metrics=row)
            if step in marks:
                atomic_torch(out/f'step_{step}.pt',ck)
                atomic_torch(out/f'step_{step}_ema.pt',dict(**checkpoint_base,state_dict={k:t.cpu().clone() for k,t in ema.items()},step=step,metrics=row,ema_decay=cfg['ema_decay']))
            if vm['selection_loss']<best:best=vm['selection_loss'];atomic_torch(out/'best_validation.pt',ck)
            save(out/'metrics'/f'step_{step}.json',row)
            atomic_torch(out/'resume.pt',dict(**ck,optimizer=opt.state_dict(),ema={k:t.cpu() for k,t in ema.items()},sampler_state=sampler.get_state(),aug_state=aug.get_state(),
                cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if dev=='cuda' else [],wall_s=row['wall_s'],batch_chain=chain,best_validation=best,device=dev,source_hashes=sources))
            with (out/'training.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            fc=row['reaction']['first_chunk_same_state']
            print(f'{name} {step}/{updates}: train={tm["selection_loss"]:.5f} R5={vm["selection_loss"]:.5f} S2-S0={fc["S2_minus_S0_deg"]:.3f}deg  {row["wall_s"]/60:.1f} min',flush=True)
    if end==updates:
        save(done,dict(config=cfg,data=info,updates=updates,final=f'step_{updates}.pt',final_ema=f'step_{updates}_ema.pt',
                       checkpoint_sha256=sha(out/f'step_{updates}.pt'),batch_chain=chain,wall_s=wall0+time.monotonic()-beg))
        (out/'resume.pt').unlink();print('TRAIN COMPLETE',name,flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('names',nargs='+',choices=list(config()['variants']));a.add_argument('--stop-at',type=int);args=a.parse_args()
    for n in args.names:run(n,args.stop_at)
