"""Matched normal Teacher observations; no rollout or policy adoption."""
import json,sys
from pathlib import Path
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from vla.checkpoint import load
from m2_train import evaluate
from m2_d5_analyze import save,sha,tool
from mycobot_280_gazebo.kinematics import forward
BASE=ROOT/'experiments/vla/artifacts/w1_series_20261118';SOURCE=ROOT/'experiments/vla/artifacts/b_series_20261118'
torch.set_num_threads(2);cache=SOURCE/'cache/B1/features.pt';assert sha(cache)==json.loads((cache.parent/'cache.json').read_text())['cache_sha256']
p=torch.load(cache,map_location='cpu',weights_only=True);data={k:p[k].cuda() for k in ['state','action','mask','text_features']};data.update(visual=p['patch_features'].cuda(),contract=p['contract']);rows={}
paths={'B1':SOURCE/'models/B1/best.pt','F0':ROOT/'experiments/vla/artifacts/f_series_20261118/models/F0/step_2000.pt','W1':BASE/'model/best.pt'}
for name,path in paths.items():
    model,ck=load(path,device='cuda');assert ck['contract']==p['contract']
    metrics=evaluate(model,data,save_predictions=True);pred=metrics.pop('predictions').numpy();n=p['contract']['normalization']['action'];pred[:,:,:6]=pred[:,:,:6]*n['std']+n['mean'];truth=p['physical_action'].numpy();mask=p['mask'].numpy();err=abs(pred-truth);groups={}
    for group,ix in [('K2',[1,2]),('alternative_K2',[2,3]),('H16',list(range(16)))]:
        v=mask[:,ix];e=err[:,ix][v];a=pred[:,ix,:6][v];b=truth[:,ix,:6][v];tcp=np.array([np.linalg.norm(forward(x,tool)[:3,3]-forward(y,tool)[:3,3])*1000 for x,y in zip(a,b)])
        groups[group]=dict(valid_targets=len(e),arm_mae_rad=float(e[:,:6].mean()),gripper_mae=float(e[:,6].mean()),axis_p95=np.percentile(e,95,axis=0),axis_max=e.max(0),tcp_p95_mm=np.percentile(tcp,95),tcp_max_mm=tcp.max())
    first=[]
    for ep in sorted(set(p['episode_ids'])):
        i=p['episode_ids'].index(ep);first.append(dict(episode=ep,tcp_mm=float(np.linalg.norm(forward(pred[i,1,:6],tool)[:3,3]-forward(truth[i,1,:6],tool)[:3,3])*1000)))
    rows[name]=dict(checkpoint_sha256=sha(path),step=ck['step'],groups=groups,first_targets=first,first_target_tcp_mean_mm=float(np.mean([r['tcp_mm'] for r in first])),unweighted_H16=metrics)
    print('COMPARE',name,'first TCP',rows[name]['first_target_tcp_mean_mm'],'K2 arm',groups['K2']['arm_mae_rad'],flush=True)
    del model
save(BASE/'comparison.json',dict(scope='Same six normal training episodes; not independent success test. F0 is B1 plus 2000 updates, not a loss-only control.',source_cache_sha256=sha(cache),models=rows,gripper_range_issue_separate=True))
print('OFFLINE COMPLETE. No simulation run and no policy adoption.',flush=True)
