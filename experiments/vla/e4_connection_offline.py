"""Frozen K8 log feasibility, not a closed-loop success estimate."""
import json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from vla.chunk_connection import connect
A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_connection_20261125'


def run():
    rows=[]
    for p in sorted((A/'e4_k8_20261125/evaluation/k8/E4_s43').glob('*/metadata.json')):
        m=json.loads(p.read_text());commands=json.loads((p.parent/'policy_commands.json').read_text())
        for i,c in enumerate(commands):
            if not c.get('selected_indices') or 'current_velocity' not in c:continue
            a=np.array(c['predicted_chunk'])[c['selected_indices']]
            row=dict(condition=p.parent.name,command_index=i,original_rejection=c.get('rejection'))
            for mode in ['C1','C2']:
                t=time.monotonic();r=connect(a,c['absolute_times'],c['current_qg'],c['header_start_sim'],c['current_velocity'],m['contract'],mode)
                r['compute_wall_s']=time.monotonic()-t;row[mode]=r
            rows.append(row)
    summary={}
    for mode in ['C1','C2']:
        def counts(sub):return dict(total=len(sub),feasible=sum(r[mode]['ok'] for r in sub))
        summary[mode]=dict(all=counts(rows),original_acceleration_rejected=counts([r for r in rows if r['original_rejection']=='acceleration_limit']),
            originally_accepted=counts([r for r in rows if r['original_rejection'] is None]),
            compute_p95_s=float(np.percentile([r[mode]['compute_wall_s'] for r in rows],95)))
    OUT.mkdir(exist_ok=True)
    (OUT/'offline.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
