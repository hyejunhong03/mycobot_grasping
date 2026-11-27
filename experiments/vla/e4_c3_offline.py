"""C3 frozen-log audit. Run locally; does not launch Gazebo."""
import hashlib,json,sys,time
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from vla.chunk_connection_c3 import connect_c3
A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_c3_20261125'


def run():
    rows=[];sources={}
    for p in sorted((A/'e4_k8_20261125/evaluation/k8/E4_s43').glob('*/metadata.json')):
        m=json.loads(p.read_text());cp=p.parent/'policy_commands.json';commands=json.loads(cp.read_text())
        for source in [p,cp]:sources[str(source.relative_to(ROOT))]=hashlib.sha256(source.read_bytes()).hexdigest()
        for i,c in enumerate(commands):
            if not c.get('selected_indices') or 'current_velocity' not in c:continue
            a=np.array(c['predicted_chunk'])[c['selected_indices']];t=time.monotonic()
            r=connect_c3(a,c['absolute_times'],c['current_qg'],c['header_start_sim'],c['current_velocity'],m['contract'])
            rows.append(dict(condition=p.parent.name,command_index=i,original_rejection=c.get('rejection'),
                compute_wall_s=time.monotonic()-t,connection=r))
        print(f'{p.parent.name}: {len(rows)} commands audited',flush=True)
    def counts(sub):return dict(total=len(sub),feasible=sum(r['connection']['ok'] for r in sub))
    summary=dict(all=counts(rows),originally_accepted=counts([r for r in rows if r['original_rejection'] is None]),
        original_acceleration_rejected=counts([r for r in rows if r['original_rejection']=='acceleration_limit']),
        failure_reasons=dict(Counter(r['connection']['reason'] for r in rows if not r['connection']['ok'])),
        compute_p95_s=float(np.percentile([r['compute_wall_s'] for r in rows],95)))
    for f in ['vla/chunk_connection_c3.py','vla/chunk_connection.py','vla/contracts.py','experiments/vla/e4_c3_offline.py']:
        sources[f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    OUT.mkdir(exist_ok=True)
    (OUT/'offline.json').write_text(json.dumps(dict(summary=summary,rows=rows,sources=sources),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
