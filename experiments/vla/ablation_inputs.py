#!/usr/bin/env python3
"""Offline input ablation for B1/F0: does the action come from the wrist RGB or the joint state?

Uses the cached training observations (CLIP patch features, normalized state, targets) of the
three distinct teacher trajectories S0_00/S1_00/S2_00, paired by time since episode start.
Weights are unchanged; z=0 as at inference. For a base scene A and partner scene B at the
same time t, the conditions are

  normal       (rgb_A, state_A)
  rgb_swap     (rgb_B, state_A)        changed RGB, same joint state
  state_swap   (rgb_A, state_B)        same RGB, changed joint state
  rgb_mean     (mean patch, state_A)   RGB features replaced by the dataset-mean patch tokens
  rgb_zero     (zeros, state_A)
  q5_fixed     (rgb_A, state_A with q5 held at its t=0 value)

Following fraction: projection of the prediction change onto the teacher difference,
f = <pred(cond)-pred(normal), target_B-target_A> / ||target_B-target_A||^2, per joint over the
16-step chunk. f=1 means the output moved all the way to scene B's trajectory, f=0 not at all.
For rgb_swap f measures how much the image drives the action; for state_swap, the state.

Part 2 encodes the first policy image of each gen_eval rollout (same initial pose, different
cube position) and compares the predicted j1 at the end of the first chunk.

    python3 experiments/vla/ablation_inputs.py [--json out.json]
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch,yaml,cv2
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from vla.checkpoint import load

V=ROOT/'experiments/vla';A=V/'artifacts'
CACHE=A/'b_series_20261118/cache/B1/features.pt'
MODELS={k:Path(v) for k,v in json.loads((A/'f_series_20261118/selection.json').read_text())['paths'].items() if k in ('B1','F0')}
SCENES=['S0_00','S1_00','S2_00'];PAIRS=[('S0_00','S2_00'),('S2_00','S0_00'),('S0_00','S1_00'),('S1_00','S2_00')]
WINDOW=(0.,4.5)  # approach: base swing and descent, where the three trajectories diverge
dev='cuda' if torch.cuda.is_available() else 'cpu'


def episodes(p):
    e=np.array(p['episode_ids']);t=np.array(p['t_obs']);out={}
    for s in SCENES:
        i=np.flatnonzero(e==s);out[s]=dict(idx=i,t=t[i]-t[i][0])
    return out


def predict(model,vis,text,state,denorm):
    with torch.inference_mode():
        y=torch.cat([model.predict(vis[k:k+256].to(dev),text[k:k+256].to(dev),state[k:k+256].to(dev)).cpu() for k in range(0,len(state),256)]).numpy()
    y[...,:6]=y[...,:6]*denorm[1]+denorm[0];return y


def follow(dpred,dtarget):
    """Per-joint projection fraction over samples x horizon; also the j1 mean |change| in degrees."""
    num=(dpred*dtarget).sum((0,1));den=(dtarget**2).sum((0,1));return num/np.maximum(den,1e-12)


def part1(model,ck,p,ep):
    norm=ck['contract']['normalization'];denorm=(np.array(norm['action']['mean']),np.array(norm['action']['std']))
    vis=p['patch_features'];text=p['text_features'];state=p['state'];target=p['physical_action'].numpy();mask=p['mask'].numpy()
    mean_patch=vis.mean(0,keepdim=True)
    res={}
    for a,b in PAIRS:
        ia=ep[a]['idx'];ta=ep[a]['t'];sel=(ta>=WINDOW[0])&(ta<=WINDOW[1]);ia=ia[sel];ta=ta[sel]
        ib=ep[b]['idx'][np.clip(np.searchsorted(ep[b]['t'],ta),0,len(ep[b]['idx'])-1)]
        st=state[ia].clone();q5=st.clone();q5[:,4]=state[ep[a]['idx'][0],4]
        conds=dict(normal=(vis[ia],st),rgb_swap=(vis[ib],st),state_swap=(vis[ia],state[ib]),
                   rgb_mean=(mean_patch.expand(len(ia),-1,-1),st),rgb_zero=(torch.zeros_like(vis[ia]),st),q5_fixed=(vis[ia],q5))
        pred={k:predict(model,v,text[ia],s,denorm) for k,(v,s) in conds.items()}
        m=(mask[ia]&mask[ib])[...,None];dt=(target[ib]-target[ia])*m
        row=dict(samples=int(len(ia)),teacher_j1_diff_deg=float(np.degrees(np.abs(dt[...,0]).sum()/m.sum())),
                 normal_err_j1_deg=float(np.degrees(np.abs((pred['normal']-target[ia])[...,0]*m[...,0]).sum()/m.sum())))
        for k in conds:
            if k=='normal':continue
            d=(pred[k]-pred['normal'])*m;f=follow(d[...,:6],dt[...,:6])
            row[k]=dict(follow_j1=float(f[0]),follow_arm=f.round(3).tolist(),mean_abs_change_j1_deg=float(np.degrees(np.abs(d[...,0]).sum()/m.sum())),
                        mean_abs_change_arm_deg=float(np.degrees(np.abs(d[...,:6]).sum()/(m.sum()*6))))
        res[f'{a}->{b}']=row
    # q5_fixed and masking are pairing-free: also report over each scene's full approach
    return res


def part3(model,ck,p,ep):
    """Physical offset of one state joint on S0_00 inputs (RGB unchanged); follow fraction toward S2_00."""
    norm=ck['contract']['normalization'];denorm=(np.array(norm['action']['mean']),np.array(norm['action']['std']));sd=np.array(norm['state']['std'])
    vis=p['patch_features'];text=p['text_features'];state=p['state'];target=p['physical_action'].numpy();mask=p['mask'].numpy()
    ia=ep['S0_00']['idx'];ta=ep['S0_00']['t'];sel=(ta>=WINDOW[0])&(ta<=WINDOW[1]);ia=ia[sel];ta=ta[sel]
    ib=ep['S2_00']['idx'][np.clip(np.searchsorted(ep['S2_00']['t'],ta),0,len(ep['S2_00']['idx'])-1)]
    m=(mask[ia]&mask[ib])[...,None];dt=(target[ib]-target[ia])*m;base=predict(model,vis[ia],text[ia],state[ia],denorm);out={}
    for j,d in [(4,-.005),(4,-.002),(4,-.001),(4,.001),(4,.002),(4,.005),(0,-.03),(0,-.005),(0,.005),(0,.03),(1,.005)]:
        st=state[ia].clone();st[:,j]+=d/sd[j];y=predict(model,vis[ia],text[ia],st,denorm);dd=(y-base)*m
        out[f'j{j+1}{d:+.3f}']=dict(sigma=float(d/sd[j]),follow_j1_toward_S2=float(follow(dd[...,:6],dt[...,:6])[0]),mean_change_j1_deg=float(np.degrees((dd[...,0]).sum()/m.sum())))
    return out


def part2(model,ck,p):
    """First policy image of each gen_eval rollout: same initial state, different cube."""
    from vla.models.clip_encoder import FrozenCLIP
    cfg=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
    enc=FrozenCLIP(cfg['clip']).to(dev).eval()
    norm=ck['contract']['normalization'];denorm=(np.array(norm['action']['mean']),np.array(norm['action']['std']))
    ep=episodes(p);text=p['text_features'][:1]
    rows=[];roots=sorted((A/'gen_eval_20261120/k8/B1').glob('*/policy_rgb/000000.png'))
    roots+=sorted((A/'exec_variants_20261119/k8/B1').glob('normal_00/policy_rgb/000000.png'))
    seen=set()
    for png in roots:
        cond=png.parent.parent.name;model_name=png.parent.parent.parent.name
        if cond.startswith(('q5','j1','j2')) or cond in seen:continue
        seen.add(cond)
        r=json.loads((png.parent.parent/'result.json').read_text())
        rgb=cv2.cvtColor(cv2.imread(str(png)),cv2.COLOR_BGR2RGB).transpose(2,0,1)
        with torch.inference_mode():vis=enc.images(torch.from_numpy(rgb[None].copy()))['patch'].cpu()
        state0=p['state'][ep['S0_00']['idx'][0]][None]  # identical observation pose in every rollout
        y=predict(model,vis,text,state0,denorm)[0]
        rows.append(dict(condition='S0' if cond=='normal_00' else cond,object_xy=r.get('object_xy',[0.18,0.0]),
                         j1_chunk_end_deg=float(np.degrees(y[-1,0])),j1_chunk_mid_deg=float(np.degrees(y[7,0]))))
    # teacher reference at the same chunk end for the trained scenes
    tgt=p['physical_action'].numpy()
    ref={s:float(np.degrees(tgt[ep[s]['idx'][0],-1,0])) for s in SCENES}
    return dict(rows=rows,teacher_chunk_end_j1_deg=ref)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--json',type=Path,default=A/'ablation_20261123/ablation_inputs.json');ap.add_argument('--models',nargs='*',help='name=checkpoint');a=ap.parse_args()
    if a.models:MODELS={k:Path(v) for k,v in (x.split('=',1) for x in a.models)}
    a.json.parent.mkdir(parents=True,exist_ok=True)
    p=torch.load(CACHE,map_location='cpu',weights_only=True);ep=episodes(p);out={}
    for name,path in MODELS.items():
        model,ck=load(path,device=dev);ck['_name']=name
        assert ck['contract']['normalization']==p['contract']['normalization']
        out[name]=dict(part1=part1(model,ck,p,ep),part2=part2(model,ck,p),part3=part3(model,ck,p,ep))
    a.json.write_text(json.dumps(out,indent=2))
    for name,r in out.items():
        print(f'\n=== {name}  (follow fraction of j1 toward partner trajectory; window {WINDOW[0]}-{WINDOW[1]} s)')
        print(f"{'pair':16s} {'teach|d|':>8s} {'rgb_swap':>9s} {'state_swap':>10s} {'rgb_mean':>9s} {'rgb_zero':>9s} {'q5_fixed':>9s}   |change j1| deg: rgb_swap/state_swap/rgb_mean/q5_fixed")
        for pair,row in r['part1'].items():
            f=lambda k:row[k]['follow_j1'];c=lambda k:row[k]['mean_abs_change_j1_deg']
            print(f"{pair:16s} {row['teacher_j1_diff_deg']:8.2f} {f('rgb_swap'):9.3f} {f('state_swap'):10.3f} {f('rgb_mean'):9.3f} {f('rgb_zero'):9.3f} {f('q5_fixed'):9.3f}   "
                  f"{c('rgb_swap'):.2f}/{c('state_swap'):.2f}/{c('rgb_mean'):.2f}/{c('q5_fixed'):.2f}")
        print('first-chunk j1 at chunk end, same initial state, different cube image:')
        for row in r['part2']['rows']:print(f"  {row['condition']:14s} xy={row['object_xy']}  j1_end={row['j1_chunk_end_deg']:.2f}  j1_mid={row['j1_chunk_mid_deg']:.2f}")
        print('state offset on S0 inputs (RGB unchanged): follow toward S2 / mean j1 change deg')
        for k,v in r['part3'].items():print(f"  {k:10s} {v['sigma']:+6.2f} sigma  follow={v['follow_j1_toward_S2']:+.3f}  dj1={v['mean_change_j1_deg']:+.2f}")
        print('  teacher chunk-end j1:',{k:round(v,2) for k,v in r['part2']['teacher_chunk_end_j1_deg'].items()})
