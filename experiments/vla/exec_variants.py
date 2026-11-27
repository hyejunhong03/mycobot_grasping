#!/usr/bin/env python3
"""B1/F0 rollouts under execution-only changes: temporal ensembling and/or chunk length K.

Same checkpoints, scene, executor, limits and b_evaluate.run as F-series/tol_reeval; only
how a predicted chunk becomes a command changes. measurement_tolerance stays at the
tol_reeval value (0.005) so tol_reeval_20261119 is the K2/no-ensembling baseline.

  --te          ACT temporal ensembling: each commanded target time is the weighted mean
                of every still-live predicted chunk that covers it (linear interpolation on
                each chunk's own 0.1 s grid), weights exp(-m*i) with i=0 the oldest chunk
                (ACT, Zhao et al. 2023, m=0.01). Applied to all 7 outputs.
  --k N         timing.execute_steps (default 2). Under complete_chunk the next
                observation waits for the chunk, so K is also the open-loop length.

    python3 experiments/vla/exec_variants.py --name te_k2 --te
    python3 experiments/vla/exec_variants.py --name k4 --k 4
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,rclpy
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
import b_evaluate,m2_runtime
from vla.contracts import ChunkGate

F=ROOT/'experiments/vla/artifacts/f_series_20261118'


def ensembling_gate(m):
    class EnsemblingGate(ChunkGate):
        def select(self,actions,t_obs,now,episode,epoch,config):
            selected,times,keep=super().select(actions,t_obs,now,episode,epoch,config)
            history=self.__dict__.setdefault('_chunks',[])
            a=np.asarray(actions,dtype=float);targets=t_obs+(np.arange(len(a))+1)*config['timing']['dt_s']
            history.append((targets,a))
            history[:]=[(tg,ac) for tg,ac in history if tg[-1]>=now]  # oldest first
            if not len(keep):return selected,times,keep
            out=[]
            for t in times:
                vals,weights=[],[]
                for i,(tg,ac) in enumerate(history):
                    if tg[0]-1e-9<=t<=tg[-1]+1e-9:
                        vals.append([np.interp(t,tg,ac[:,c]) for c in range(ac.shape[1])]);weights.append(np.exp(-m*i))
                w=np.array(weights)/np.sum(weights);out.append(w@np.array(vals))
            return np.array(out),times,keep
    return EnsemblingGate


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--te',action='store_true')
    p.add_argument('--te-m',type=float,default=0.01);p.add_argument('--k',type=int,default=2)
    p.add_argument('--tolerance',type=float,default=0.005);p.add_argument('--models',nargs='+',default=['B1','F0'])
    p.add_argument('--replicas',type=int,default=3)
    p.add_argument('--root',type=Path,default=ROOT/'experiments/vla/artifacts/exec_variants_20261119')
    a=p.parse_args();out=a.root/a.name;out.mkdir(parents=True,exist_ok=True)
    paths={k:Path(v) for k,v in json.loads((F/'selection.json').read_text())['paths'].items() if k in a.models}
    original=b_evaluate.EvaluationCollector.__init__
    def patched(self,cfg,*rest):
        cfg=dict(cfg);cfg['measurement_tolerance']=a.tolerance;cfg['timing']=dict(cfg['timing'],execute_steps=a.k)
        original(self,cfg,*rest)
    b_evaluate.EvaluationCollector.__init__=patched
    if a.te:m2_runtime.ChunkGate=ensembling_gate(a.te_m)
    (out/'override.json').write_text(json.dumps(dict(name=a.name,temporal_ensembling=a.te,te_m=a.te_m if a.te else None,execute_steps=a.k,
        measurement_tolerance=a.tolerance,checkpoints={k:str(v) for k,v in paths.items()},
        unchanged='checkpoints, executor mode complete_chunk, command/velocity/acceleration limits, scene, instruction'),indent=2))
    rclpy.init(args=[])
    try:b_evaluate.run(list(paths),a.replicas,True,output_root=out,checkpoints=paths)
    finally:rclpy.shutdown()
