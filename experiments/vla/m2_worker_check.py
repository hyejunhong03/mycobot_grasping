#!/usr/bin/env python3
"""Compare process worker output against the same checkpoint/cache on one M1 frame."""
import sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np,torch,cv2
from vla.checkpoint import load
from vla.inference_worker import PolicyWorker
from vla.probe import square224
from vla.models.clip_encoder import FrozenCLIP

def main():
    root=ROOT/'experiments/vla/artifacts';data=torch.load(root/'m2_cache/features.pt',weights_only=True);ep=root/'m1_z20/episodes'/data['episode_ids'][0];steps=np.load(ep/'steps.npz');index=int(steps['frame_index'][data['step_ids'][0]]);rgb=cv2.cvtColor(square224(cv2.imread(str(ep/f'rgb/{index:06d}.png'))),cv2.COLOR_BGR2RGB).transpose(2,0,1);result={};torch.set_num_threads(2);encoder=FrozenCLIP(data['config']['clip']).to('cuda')
    feature=encoder.images(torch.from_numpy(rgb[None]));text=encoder.texts(['pick the red cube'])
    for mode in ('global','patch'):
        ck=root/f'm2_{mode}_matched/best.pt';model,checkpoint=load(ck,device='cuda');norm=checkpoint['contract']['normalization']['action'];worker=PolicyWorker(ck,data['config']['clip'],'pick the red cube');latencies=[]
        with torch.inference_mode():expected=model.predict(feature[mode],text,data['state'][:1].cuda())[0].cpu().numpy()
        expected[:,:6]=expected[:,:6]*np.array(norm['std'])+np.array(norm['mean'])
        delta=0
        try:
            for _ in range(5):
                request=worker.submit(rgb,data['state'][:1].numpy());deadline=time.monotonic()+2
                while not request.done():
                    if time.monotonic()>deadline:raise RuntimeError('worker benchmark timeout')
                    time.sleep(.001)
                pred=request.result();delta=max(delta,float(abs(pred-expected).max()));latencies.append(request.reply['compute_wall_s'])
        finally:worker.close()
        print('comparison',mode,delta,'frozen',worker.before==worker.after,flush=True)
        assert delta<1e-5 and worker.before==worker.after
        result[mode]=dict(max_prediction_difference=delta,compute_wall_s=latencies,changed_clip_tensors=0);print(mode,result[mode],flush=True)
    (root/'m2_execution_fix/worker_check.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
