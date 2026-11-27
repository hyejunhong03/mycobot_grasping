import json,sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from r_prepare import SOURCE
from m2_d5_analyze import save,sha,tool
from vla.checkpoint import load
from mycobot_280_gazebo.kinematics import forward
BASE=ROOT/'experiments/vla/artifacts/f_series_20261118';RBASE=ROOT/'experiments/vla/artifacts/r_series_20261118'
torch.set_num_threads(2);p=torch.load(SOURCE/'cache/B3/features.pt',map_location='cpu',weights_only=True);g=dict(np.load(RBASE/'groups.npz'));results={}
paths={'B1':SOURCE/'models/B1/best.pt'}
for name in ['F0','F1']:
 for step in [500,1000,2000]:paths[f'{name}_{step}']=BASE/'models'/name/f'step_{step}.pt'
for name,path in paths.items():
 m,c=load(path,device='cuda');pred=[]
 with torch.inference_mode():
  for i in range(0,len(p['state']),128):
   sl=slice(i,i+128);pred.append(m.predict(p['patch_features'][sl].cuda(),p['text_features'][sl].cuda(),p['state'][sl].cuda()).cpu().numpy())
 pred=np.concatenate(pred);n=c['contract']['normalization']['action'];pred[:,:,:6]=pred[:,:,:6]*n['std']+n['mean'];truth=p['physical_action'].numpy();err=abs(pred-truth);rows={}
 for group in ['normal','correction','post_recovery']:
  ix=g[group];valid=p['mask'].numpy()[ix,1:3];e=err[ix,1:3][valid];a=pred[ix,1:3,:6][valid];b=truth[ix,1:3,:6][valid];tcp=np.array([np.linalg.norm(forward(x,tool)[:3,3]-forward(y,tool)[:3,3])*1000 for x,y in zip(a,b)])
  rows[group]=dict(count=len(e),K2_axis_p95=np.percentile(e,95,axis=0),K2_axis_max=e.max(axis=0),K2_tcp_p95_mm=np.percentile(tcp,95),K2_tcp_max_mm=tcp.max())
 results[name]=dict(checkpoint_sha256=sha(path),groups=rows)
 save(BASE/'offline_K2.json',results);print('OFFLINE',name,flush=True)
 del m
