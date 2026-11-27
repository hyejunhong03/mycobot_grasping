import json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];SOURCE=ROOT/'experiments/vla/artifacts/gripper_followup_20261118';OUT=ROOT/'experiments/vla/artifacts/gripper_physics_20261119';OUT.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text());analysis=read(SOURCE/'analysis.json');rows=[]
for r in analysis['cases']:
 p=SOURCE/r['case'];d=read(p/'diagnostic_result.json');mapping=read(p/'limits_and_mapping.json')['gripper_mapping'];names=mapping['joints'];sign=np.array(mapping['multipliers']);buckets={k:[] for k in ['pre','post']};errors={k:[] for k in buckets}
 for line in (p/'joint_controller_trace.jsonl').open():
  x=json.loads(line);t=x['stamp']-d['ready'];phase='post' if r['first_cube_contact_s'] is not None and t>=r['first_cube_contact_s'] else 'pre'
  if x['kind']=='joints':
   q=np.array([x['position'][x['names'].index(n)] for n in names]);buckets[phase].append(q-sign*q[0])
  elif x['kind']=='gripper':errors[phase].append(np.array(x['actual_position'])-x['desired_position'])
 phases={}
 for phase in buckets:
  phases[phase]=dict(samples=len(buckets[phase]),coupling_max_abs_rad=np.max(abs(np.array(buckets[phase])),axis=0).tolist() if buckets[phase] else None,tracking_max_abs_rad=np.max(abs(np.array(errors[phase])),axis=0).tolist() if errors[phase] else None)
 contacts=read(p/'contacts.json');first=next((c for c in contacts if c['states'] and c['stamp']>=d['ready']),None)
 rows.append(dict(case=r['case'],joint_order=names,phases=phases,first_contact=first,force_available=False,scope='Measured q_j - multiplier_j*q_drive; pre/post contact association, not causal proof'))
(OUT/'P2_existing.json').write_text(json.dumps(rows,indent=2)+'\n');print('P2 analyzed',len(rows),'cases')
for r in rows:
 if r['phases']['post']['samples']:print(r['case'],'post coupling max',max(r['phases']['post']['coupling_max_abs_rad']))
