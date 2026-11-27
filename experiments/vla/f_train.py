#!/usr/bin/env python3
"""Fixed-update ACT comparison with exact balanced batches; original ACT loss."""
import argparse,copy,hashlib,json,math,random,sys,time
from pathlib import Path
import numpy as np,torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from r_prepare import SOURCE
RBASE=ROOT/"experiments/vla/artifacts/r_series_20261118"
BASE=ROOT/"experiments/vla/artifacts/f_series_20261118"
from m2_d5_analyze import save,sha,tool
from mycobot_280_gazebo.kinematics import forward
from vla.models.act import ACT,loss
from vla.checkpoint import contract_id,load
from vla.data.balanced import QuotaSampler

@torch.inference_mode()
def metrics(model,data,payload,groups):
    model.eval();pred=[]
    for start in range(0,len(data['state']),128):
        sl=slice(start,start+128);pred.append(model.predict(data['visual'][sl],data['text_features'][sl],data['state'][sl]).cpu())
    pred=torch.cat(pred).numpy();norm=payload['contract']['normalization']['action'];pred[:,:,:6]=pred[:,:,:6]*np.array(norm['std'])+np.array(norm['mean'])
    error=abs(pred-payload['physical_action'].numpy());valid=payload['mask'].numpy();result={}
    for name,index in [('normal',0),('correction_chunk',1),('post_recovery',2)]:
        select=(groups['group']==index);delta=error[select][valid[select]]
        result[name+'_arm_mae_rad']=float(delta[:,:6].mean());result[name+'_gripper_mae']=float(delta[:,6].mean())
    select=groups['correction_target_mask']&(groups['group'][:,None]==1);delta=error[select]
    result.update(correction_target_arm_mae_rad=float(delta[:,:6].mean()),correction_target_gripper_mae=float(delta[:,6].mean()),correction_targets=int(select.sum()))
    first=[next(i for i,id in enumerate(payload['episode_ids']) if id==ep) for ep in sorted(set(payload['episode_ids'])) if not ep.startswith('R_')]
    tcp=[float(np.linalg.norm(forward(pred[i,1,:6],tool)[:3,3]-forward(payload['physical_action'][i,1,:6].numpy(),tool)[:3,3])*1000) for i in first]
    result['first_target_tcp_mm']=float(np.mean(tcp));result['first_target_tcp_each_mm']=tcp
    return result

def run(name):
    out=BASE/'models'/name;out.mkdir(parents=True,exist_ok=False)
    audit=json.loads((RBASE/'group_audit.json').read_text());cfg={'training':{name+'_updates':2000},'sampler':{'groups':['normal'] if name=='F0' else ['normal','correction','post_recovery'],name:[1.] if name=='F0' else [.7,.2,.1]}}
    cache=SOURCE/'cache/B3/features.pt';assert sha(cache)==audit['source_cache_sha256'];assert sha(RBASE/'groups.npz')==audit['group_file_sha256']
    payload=torch.load(cache,map_location='cpu',weights_only=True);groups=dict(np.load(RBASE/'groups.npz'))
    tc=copy.deepcopy(payload['config']['training']);steps=cfg['training'][name+'_updates'];tc.update(steps=steps,learning_rate=1e-5,min_learning_rate=1e-5,selection='preservation_gate_then_correction_error',evaluate_every=500)
    device='cuda';assert torch.cuda.is_available();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    random.seed(tc['seed']);np.random.seed(tc['seed']);torch.manual_seed(tc['seed']);model,initial=load(SOURCE/'models/B1/best.pt',device=device)
    assert initial['contract']==payload['contract']
    assert all(torch.equal(v.cpu(),initial['state_dict'][k].cpu()) for k,v in model.state_dict().items())
    opt=torch.optim.AdamW(model.parameters(),lr=tc['learning_rate'],weight_decay=tc['weight_decay'])
    sampler=QuotaSampler([groups[g] for g in cfg['sampler']['groups']],cfg['sampler'][name],64,device,tc['seed']);torch.manual_seed(tc['seed']+1)
    data={k:payload[k].to(device) for k in ['state','action','mask','text_features']};data['visual']=payload['patch_features'].to(device)
    if not (BASE/'B1_offline.json').exists():
        rng_cpu=torch.get_rng_state();rng_cuda=torch.cuda.get_rng_state_all()
        base,ck=load(SOURCE/'models/B1/best.pt',device=device);assert ck['contract']==payload['contract'];save(BASE/'B1_offline.json',metrics(base,data,payload,groups));del base
        torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state_all(rng_cuda)
    baseline,baseline_ck=load(SOURCE/'models/B1/best.pt',device=device)
    model.eval();baseline.eval()
    with torch.inference_mode():
        assert torch.equal(model.predict(data['visual'][:64],data['text_features'][:64],data['state'][:64]),baseline.predict(data['visual'][:64],data['text_features'][:64],data['state'][:64]))
    del baseline
    torch.manual_seed(tc['seed']+1)
    save(out/'initialization.json',dict(B1_sha256=sha(SOURCE/'models/B1/best.pt'),all_tensors_exact=True,first_batch_z0_exact=True,new_optimizer=True,lr=1e-5))
    digest=hashlib.sha256();started=time.monotonic();history=[];first3000=None
    for step in range(1,steps+1):
        model.train();ix,counts=sampler.sample();digest.update(ix.cpu().numpy().tobytes())
        lr=tc['min_learning_rate']+(tc['learning_rate']-tc['min_learning_rate'])*.5*(1+math.cos(math.pi*(step-1)/3000)) if step<=3000 else tc['min_learning_rate']
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True);output=model(data['visual'][ix],data['text_features'][ix],data['state'][ix],actions=data['action'][ix],action_mask=data['mask'][ix]);values=loss(output,data['action'][ix],data['mask'][ix],tc['gripper_weight'],tc['kl_weight'])
        if not torch.isfinite(values['total']):raise RuntimeError('Nonfinite loss')
        values['total'].backward();torch.nn.utils.clip_grad_norm_(model.parameters(),tc['clip_grad_norm']);opt.step()
        if step==1 or step%tc['evaluate_every']==0 or step==steps:
            metric=metrics(model,data,payload,groups);row=dict(step=step,wall_s=time.monotonic()-started,lr=lr,sampled_counts=sampler.counts.copy(),metrics=metric,train={k:float(v.detach()) for k,v in values.items()});history.append(row)
            save(out/'history.json',history);print(name,step,'normal',metric['normal_arm_mae_rad'],'correction',metric['correction_target_arm_mae_rad'],'firstTCP',metric['first_target_tcp_mm'],flush=True)
        if step in [500,1000,2000]:
            checkpoint=dict(state_dict={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},model_config=payload['config']['model'],visual_mode='patch',contract=payload['contract'],contract_sha256=contract_id(payload['contract']),training_config=tc,step=step,metrics=metric,source_cache_sha256=audit['source_cache_sha256'],B1_sha256=sha(SOURCE/'models/B1/best.pt'),new_optimizer=True,episode_ids=payload['episode_ids'],step_ids=payload['step_ids'],t_obs=payload['t_obs'],balanced_ratios=cfg['sampler'][name])
            torch.save(checkpoint,out/f'step_{step}.pt')
        if step==3000:
            first3000={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if name=='R3':
                reference=torch.load(BASE/'models/R1/last.pt',map_location='cpu',weights_only=True)
                assert all(torch.equal(v,reference['state_dict'][k]) for k,v in first3000.items()),'R3 first 3000 updates differ from R1'
    experiment=copy.deepcopy(payload['config']);experiment['training']=tc;experiment['balanced_sampling']=cfg
    ck=dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},model_config=payload['config']['model'],visual_mode='patch',contract=payload['contract'],contract_sha256=contract_id(payload['contract']),training_config=tc,experiment_config=experiment,step=steps,metrics=metric,source_cache_sha256=audit['source_cache_sha256'],sampler_seed=tc['seed'],posterior_noise_seed=tc['seed']+1,balanced_ratios=cfg['sampler'][name],group_manifest_sha256=audit['group_file_sha256'])
    torch.save(ck,out/'last.pt');save(out/'result.json',dict(model=name,updates=steps,metrics=metric,sampled_counts=sampler.counts,requested_ratios=cfg['sampler'][name],observed_ratios=sampler.counts/(steps*64),minibatch_sha256=digest.hexdigest(),checkpoint_sha256=sha(out/'last.pt'),source_cache_sha256=audit['source_cache_sha256'],R3_prefix_equal_R1=True if name=='R3' else None,wall_s=time.monotonic()-started))
    print('COMPLETE',name,flush=True)

def gate():
    cfg=yaml.safe_load((ROOT/'configs/vla/r_series.yaml').read_text());baseline=json.loads((BASE/'B1_offline.json').read_text());r=json.loads((BASE/'models/R1/result.json').read_text())['metrics'];keys=cfg['r3_gate']['metrics'];ratios={k:r[k]/baseline[k] for k in keys};passed=all(v<=cfg['r3_gate']['max_ratio_to_B1'] for v in ratios.values())
    save(BASE/'R3_decision.json',dict(passed=passed,ratios=ratios,threshold=cfg['r3_gate']['max_ratio_to_B1'],baseline={k:baseline[k] for k in keys},R1={k:r[k] for k in keys},decision='Run R3 at 6000 with exact R1 prefix' if passed else 'Defer R3: R1 normal reproduction not preserved under preregistered tolerance'))
    return passed

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='*');p.add_argument('--gate-r3',action='store_true');a=p.parse_args()
    for name in a.names:run(name)
    if a.gate_r3:
        passed=gate();print('R3 GATE',passed,flush=True)
        if passed:run('R3')
