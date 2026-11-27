import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_diagnostic_common import save
BASE=ROOT/'experiments/vla/artifacts/gripper_followup_20261118'
rows=[]
for p in sorted(BASE.glob('G*')):
 if not (p/'diagnostic_result.json').exists():continue
 read=lambda name:json.loads((p/name).read_text())
 r=read('diagnostic_result.json');spec=read('limits_and_mapping.json');mapping=spec['gripper_mapping'];series={};tracking={};norm=[]
 for line in (p/'joint_controller_trace.jsonl').open():
  x=json.loads(line)
  if not r['ready']<=x['stamp']<=r['end']:continue
  if x['kind']=='joints':
   for name,pos,vel in zip(x['names'],x['position'],x['velocity']):series.setdefault(name,[]).append([x['stamp']-r['ready'],pos,vel])
  elif x['kind'] in ['arm','gripper']:
   for i,name in enumerate(x['names']):tracking.setdefault(name,[]).append(abs(x['desired_position'][i]-x['actual_position'][i]))
 joints={}
 for name,seq in series.items():
  a=np.array(seq);lim=spec['limits'].get(name,{})
  if 'lower' not in lim:continue
  low,high=float(lim['lower']),float(lim['upper']);excess=np.maximum(np.maximum(low-a[:,1],a[:,1]-high),0);ix=np.flatnonzero(excess>0);tol=np.flatnonzero(excess>1e-4)
  joints[name]=dict(urdf_lower_rad=low,urdf_upper_rad=high,min_rad=a[:,1].min(),max_rad=a[:,1].max(),max_abs_velocity_rad_s=abs(a[:,2]).max(),first_strict_exceed_s=float(a[ix[0],0]) if len(ix) else None,first_exceed_over_1e4_rad_s=float(a[tol[0],0]) if len(tol) else None,max_excess_rad=excess.max(),tracking_max_rad=max(tracking[name]) if name in tracking else None)
 drive=np.array(series[mapping['joints'][0]]);g=(drive[:,1]-mapping['closed_rad'])/(mapping['open_rad']-mapping['closed_rad']);ex=np.flatnonzero((g< -spec['normalized_tolerance'])|(g>1+spec['normalized_tolerance']))
 contacts=[c for c in read('contacts.json') if c['states'] and r['ready']<=c['stamp']<=r['end']];cube_contacts=[c for c in contacts if any('cube::' in s['collision1'] or 'cube::' in s['collision2'] for s in c['states'])]
 rows.append(dict(case=p.name,reason=r['reason'],active_s=r['end']-r['ready'],actual_g_min=g.min(),actual_g_max=g.max(),first_normalized_guard_exceed_s=float(drive[ex[0],0]) if len(ex) else None,first_cube_contact_s=cube_contacts[0]['stamp']-r['ready'] if cube_contacts else None,contact_pairs=sorted(set((s['collision1'],s['collision2']) for c in contacts for s in c['states'])),joints=joints,mapping=mapping,open_equals_drive_urdf_upper=mapping['open_rad']==float(spec['limits'][mapping['joints'][0]]['upper'])))
save(BASE/'analysis.json',dict(cases=rows,scope='G1-G4 pilot. Existing watchdog retained through final 2-second commanded hold; G7/G8 use explicitly modified command OPEN endpoint. No measurement clipping or limit changes.',measurement_note='Strict physical excess and >1e-4 rad are reported separately; latter is diagnostic, not a new safety threshold. Raw six-joint desired/actual positions and velocities are retained in joint_controller_trace.jsonl.'))
for r in rows:print(r['case'],r['reason'],'gmax',r['actual_g_max'],'contact',r['first_cube_contact_s'],flush=True)
