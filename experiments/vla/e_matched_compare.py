"""Combine seed-42 baselines, new seed-43/44 controls, and E4, without picking best seed."""
import json
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent/'artifacts';OUT=A/'e_matched_seeds_20261124'
def main():
 summary={};rows=[]
 for name in ['e_series_20261123','e4_combined_20261124','e_matched_seeds_20261124']:
  path=A/name/'summary.json'
  if path.exists():summary.update({k:v for k,v in json.loads(path.read_text()).items() if not v.get('historical_reference')})
 biaspath=A/'e_series_20261123/bias_analysis.json';bias=json.loads(biaspath.read_text())['models'] if biaspath.exists() else {}
 for family in ['E2','E3_dropout','E4']:
  for seed in [42,43,44]:
   name=family if seed==42 and family!='E4' else f'{family}_s{seed}';r=summary.get(name,{})
   row=dict(family=family,seed=seed,name=name,complete=bool(r.get('evaluation_complete')))
   if row['complete']:
    row.update(position_success=sum(r['counts'][k][0] for k in ['base','scenes','unseen']),perturb_success=r['counts']['perturb'][0])
    for k in ['grasp_tangential_slope','grasp_tangential_bias_mm','grasp_radial_slope','grasp_horizontal_mae_mm']:
     row[k]=bias.get(name,{}).get(k)
   rows.append(row)
 aggregates={}
 for family in ['E2','E3_dropout','E4']:
  group=[r for r in rows if r['family']==family and r['complete']]
  aggregates[family]={'complete_seeds':len(group),'matched_comparison_ready':len(group)==3}
  if len(group)==3:
   for key in ['position_success','perturb_success']:
    values=[r[key] for r in group];aggregates[family][key]={'mean_count':float(np.mean(values)),'sample_sd_count':float(np.std(values,ddof=1)),'per_seed':values}
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'matched_comparison.json').write_text(json.dumps(dict(rows=rows,aggregates=aggregates,caveat='One rollout per condition and training seed. Same conditions are reused; aggregate counts are descriptive, not independent trials or population confidence intervals.'),indent=2,allow_nan=False))
 print('Matched 42/43/44 comparison:')
 for r in rows:print(r['name'], f"position {r['position_success']}/12, perturb {r['perturb_success']}/9" if r['complete'] else 'PENDING')
if __name__=='__main__':main()
