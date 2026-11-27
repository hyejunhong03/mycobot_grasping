#!/usr/bin/env python3
"""Summarize all requested R-series metrics, including rejected D10 probes."""
import collections,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from r_prepare import SOURCE
BASE=ROOT/"experiments/vla/artifacts/f_series_20261118"
from m2_d5_analyze import save,sha,geometry,load_episode,TEACHER,tool
from mycobot_280_gazebo.kinematics import forward
import b_analyze


def main():
    b_analyze.BASE=BASE;b_analyze.trajectories()
    teacher=load_episode(TEACHER);tree=cKDTree(teacher['fixed'][teacher['t']<10]);rows=[];baselines=[];summary={}
    initial_target=np.load(SOURCE/'rephased_m1/episodes/S0_00/steps.npz')['action'][0]
    for p in sorted((BASE/'q5_local').glob('*/records.json')):
        name=p.parent.name;records=json.loads(p.read_text());assert len(records)==12
        nominal={r['case']['anchor']:r for r in records if r['case']['joint']==-1}
        for r in records:
            assert sha(p.parent/r['image'])==r['image_sha256']
            c=r['case'];prediction=np.array(r['prediction']);target=np.array(c['teacher_action'])
            if c['anchor']==0:target=initial_target
            if c['joint']==-1:
                after=np.array(r['after_qg']) if r['executed'] else None
                baselines.append(dict(model=name,anchor=c['anchor'],executed=r['executed'],reason=r['reason'],first_target_teacher_arm_l2_rad=float(np.linalg.norm(prediction[1,:6]-target[1,:6])),first_target_teacher_tcp_mm=float(np.linalg.norm(forward(prediction[1,:6],tool)[:3,3]-forward(target[1,:6],tool)[:3,3])*1000),path_after_mm=float(tree.query(geometry(after[None])['fixed'][0])[0]*1000) if after is not None else None));continue
            b=nominal[c['anchor']];q=np.array(r['observed_qg']);qb=np.array(b['observed_qg']);denominator=float(np.linalg.norm(q[:6]-qb[:6]));assert denominator>.001
            pb=np.array(b['prediction']);ga=None;gq5=None;after_path=None
            if r['executed'] and b['executed']:
                after=np.array(r['after_qg']);base_after=np.array(b['after_qg']);ga=float(np.linalg.norm(after[:6]-base_after[:6])/denominator);gq5=float(abs(after[4]-base_after[4])/abs(q[4]-qb[4]));after_path=float(tree.query(geometry(after[None])['fixed'][0])[0]*1000)
            rows.append(dict(model=name,anchor=c['anchor'],delta_rad=c['delta'],measured_arm_perturbation_l2_rad=denominator,G_first=float(np.linalg.norm(prediction[1,:6]-pb[1,:6])/denominator),G_last=float(np.linalg.norm(prediction[2,:6]-pb[2,:6])/denominator),G_actual=ga,G_q5_actual=gq5,executed=r['executed'],nominal_executed=b['executed'],reason=r['reason'],nominal_reason=b['reason'],path_after_mm=after_path))
        rr=[r for r in rows if r['model']==name];actual=[r['G_actual'] for r in rr if r['G_actual'] is not None]
        plus=[r for r in rr if r['delta_rad']==.005]
        summary[name]=dict(prediction_cases=len(rr),executed_perturbations=sum(r['executed'] for r in rr),actual_paired_cases=len(actual),G_first_median=float(np.median([r['G_first'] for r in rr])),G_actual_median=float(np.median(actual)) if actual else None,actual_contractions=sum(v<1 for v in actual),rejections=dict(collections.Counter(r['reason'] for r in rr if r['reason'])),heldout_plus005=plus)
    # Paired intersection avoids comparing medians on different survivor sets.
    names=sorted(summary);by={name:{(r['anchor'],r['delta_rad']):r for r in rows if r['model']==name} for name in names}
    common=set.intersection(*[{k for k,v in by[name].items() if v['G_actual'] is not None} for name in names]);common_rows={name:[by[name][k] for k in sorted(common)] for name in names}
    save(BASE/'q5_gains.json',dict(definition='||perturbed measured arm q after completed K2 - nominal measured completion q||_2 / ||perturbed observed q - nominal observed q||_2; same anchor and checkpoint. Fresh actual matching RGB in every case.',scope='Local one-chunk contraction G<1 is not full grasp recovery. Rejected or nominal-rejected pairs have undefined actual G, never zero.',rows=rows,nominal_bias=baselines,summary=summary,common_executable_case_count=len(common),common_executable_rows=common_rows))
    print('ANALYSIS COMPLETE',flush=True)
if __name__=='__main__':main()
