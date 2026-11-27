"""Small shared contracts for the E1/E2/E3 controlled experiments."""
import hashlib,json,math
from pathlib import Path
import numpy as np
import torch
import yaml
ROOT=Path(__file__).resolve().parents[2]

def config():
    # E_CONFIG selects another E-style experiment (e.g. configs/vla/e4_combined.yaml); default is the original E-series.
    import os
    return yaml.safe_load((ROOT/os.environ.get('E_CONFIG','configs/vla/e_series.yaml')).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def atomic_torch(p,x):
    p=Path(p);tmp=p.with_name(p.name+'.tmp');torch.save(x,tmp);tmp.replace(p)
def learning_rate(step,tc):
    if step<=3000:return tc['min_learning_rate']+(tc['learning_rate']-tc['min_learning_rate'])*.5*(1+math.cos(math.pi*(step-1)/3000))
    return tc['min_learning_rate']
def aligned_xy(truth,times,max_age):
    truth=np.asarray(truth);times=np.asarray(times)
    if truth.ndim!=2 or truth.shape[1]<3 or np.any(np.diff(truth[:,0])<0):raise ValueError('Invalid object truth time axis')
    ix=np.searchsorted(truth[:,0],times,side='right')-1
    safe=np.maximum(ix,0);age=times-truth[safe,0]
    valid=(ix>=0)&(age>=0)&(age<=max_age)&np.isfinite(truth[safe,1:3]).all(1)
    xy=truth[safe,1:3].copy();xy[~valid]=0
    return xy,valid

def augment(state,spec,generator):
    """Independent RNG; noise on arm only; mask the policy's whole state token."""
    result=state
    if spec['state_noise_std'] or spec['q5_noise_std']:
        scales=state.new_full((7,),spec['state_noise_std']);scales[4]=spec['q5_noise_std'];scales[6]=0
        result=state+torch.randn(state.shape,device=state.device,dtype=state.dtype,generator=generator)*scales
    mask=None
    if spec['state_dropout']:
        mask=torch.rand((len(state),),device=state.device,generator=generator)<spec['state_dropout']
    return result,mask
