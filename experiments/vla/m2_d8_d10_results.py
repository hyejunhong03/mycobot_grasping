#!/usr/bin/env python3
"""Aggregate frozen-policy ambiguity, q/g swaps and matched simulator perturbations."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_d8_d10_offline import OUT,Engine,image_rgb,TEACHER,CHECKPOINT,TRAIN
from m2_d5_analyze import read,save,sha
from m2_d6_analyze import shaped_geometry
from m2_d7_analyze import write_csv,checked_interp


def summarize_gain(rows):
    if not rows:return dict(n=0)
    result=dict(n=len(rows))
    for key in ['gain_first','gain_last','gain_actual','first_target_teacher_error_rad','path_before_mm','path_after_mm']:
        vals=[r[key] for r in rows if r.get(key) is not None]
        if vals:result[key]=dict(n=len(vals),median=float(np.median(vals)),max=float(max(vals)),min=float(min(vals)))
    result['prediction_contraction_first_count']=sum(r['gain_first']<1 for r in rows)
    result['executed_count']=sum(r.get('executed',False) for r in rows)
    result['actual_contraction_count']=sum(r.get('gain_actual') is not None and r['gain_actual']<1 for r in rows)
    result['actual_expansion_over_2_count']=sum(r.get('gain_actual') is not None and r['gain_actual']>2 for r in rows)
    result['actual_contraction_below_0_9_count']=sum(r.get('gain_actual') is not None and r['gain_actual']<.9 for r in rows)
    result['actual_near_unity_0_9_to_1_1_count']=sum(r.get('gain_actual') is not None and .9<=r['gain_actual']<=1.1 for r in rows)
    result['actual_expansion_over_1_1_count']=sum(r.get('gain_actual') is not None and r['gain_actual']>1.1 for r in rows)
    return result


def recovery_analysis(verify):
    cases=read(OUT/'D10/cases.json');offline=np.load(OUT/'D10/offline.npz')['prediction'];live=read(OUT/'D10/live/records.json')
    if verify:
        engine=Engine();differences=[]
        for r in live:
            p=OUT/'D10/live'/r['image'];assert sha(p)==r['image_sha256']
            pred=engine.predict(engine.features(image_rgb(p)),r['observed_qg'])
            differences.append(float(abs(pred-np.array(r['prediction'])).max()))
        assert max(differences)<1e-5
        engine.finish(OUT/'D10/matched_replay_integrity.json')
        save(OUT/'D10/matched_replay.json',dict(cases=len(live),max_prediction_abs_difference=max(differences)))
    steps=np.load(TEACHER/'steps.npz');m=read(TEACHER/'metadata.json');j=np.load(TEACHER/'signals.npz')['joints']
    attach=next(e['sim_s'] for e in read(TEACHER/'evaluation/attach_events.json') if e['event']=='attach')
    refq=checked_interp(j[:,0],j[:,3:10],np.arange(m['ready_sim'],attach,.01));tree=cKDTree(shaped_geometry(refq)['fixed'])
    rows=[]
    for source in ['offline','matched']:
        data=[dict(case=c,observed_qg=c['qg'],prediction=p,executed=False) for c,p in zip(cases,offline)] if source=='offline' else live
        baselines={r['case']['anchor']:r for r in data if r['case']['joint']==-1}
        for r in data:
            c=r['case'];b=baselines[c['anchor']]
            if c['joint']==-1:continue
            q=np.array(r['observed_qg']);qb=np.array(b['observed_qg']);p=np.array(r['prediction']);pb=np.array(b['prediction']);delta=np.linalg.norm(q[:6]-qb[:6]);assert delta>.001
            geom=shaped_geometry(p);current=shaped_geometry(q[None]);desired=np.array(c['teacher_action'])
            row=dict(source=source,case_id=c['case_id'],anchor=c['anchor'],joint=c['joint']+1,delta_rad=c['delta'],measured_delta_l2_rad=float(delta),
                gain_first=float(np.linalg.norm(p[1,:6]-pb[1,:6])/delta),gain_last=float(np.linalg.norm(p[2,:6]-pb[2,:6])/delta),
                first_target_teacher_error_rad=float(np.linalg.norm(p[1,:6]-desired[1,:6])),
                last_target_teacher_error_rad=float(np.linalg.norm(p[2,:6]-desired[2,:6])),
                predicted_path_first_mm=float(tree.query(geom['fixed'][1])[0]*1000),path_before_mm=float(tree.query(current['fixed'][0])[0]*1000),
                executed=r.get('executed',False),reason=r.get('reason'),gain_actual=None,path_after_mm=None)
            if row['executed']:
                assert b['executed']
                after=np.array(r['after_qg']);ab=np.array(b['after_qg']);ag=shaped_geometry(after[None])
                row.update(gain_actual=float(np.linalg.norm(after[:6]-ab[:6])/delta),path_after_mm=float(tree.query(ag['fixed'][0])[0]*1000),
                    actual_teacher_error_rad=float(np.linalg.norm(after[:6]-desired[2,:6])),
                    controller_final_arm_max_error_rad=float(abs(after[:6]-p[2,:6]).max()),
                    completion_after_last_target_s=float(r['after_sim']-r['absolute_times'][-1]))
            rows.append(row)
    write_csv(OUT/'D10/recovery_metrics.csv',rows)
    summary={}
    for source in ['offline','matched']:
        rr=[r for r in rows if r['source']==source]
        summary[source]=dict(all=summarize_gain(rr),by_joint={str(k):summarize_gain([r for r in rr if r['joint']==k]) for k in range(1,7)},
            by_anchor={str(a):summarize_gain([r for r in rr if r['anchor']==a]) for a in sorted({r['anchor'] for r in rr})})
    # Baseline errors matter: contraction relative to a biased nominal prediction is not success.
    baselines=[]
    for r in live:
        if r['case']['joint']!=-1:continue
        q=np.array(r['observed_qg']);p=np.array(r['prediction']);aft=np.array(r['after_qg']);target=np.array(r['case']['teacher_action'])
        baselines.append(dict(anchor=r['case']['anchor'],first_target_teacher_error_rad=float(np.linalg.norm(p[1,:6]-target[1,:6])),
            path_before_mm=float(tree.query(shaped_geometry(q[None])['fixed'][0])[0]*1000),
            path_after_mm=float(tree.query(shaped_geometry(aft[None])['fixed'][0])[0]*1000)))
    import torch
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=True);norm=ck['contract']['normalization']['state']
    physical=np.concatenate([np.load(TEACHER.parent/ep/'steps.npz')['qg_actual'] for ep in sorted(TRAIN)])
    summary.update(baselines=baselines,normalization=norm,training_arm_min=physical[:,:6].min(0),training_arm_max=physical[:,:6].max(0),
        joint5_perturbation_standard_deviations={str(d):d/norm['std'][4] for d in [.005,.01,.02]},
        definitions=dict(gain='||perturbed output minus nominal output||_2 / ||perturbed observed q6 minus nominal observed q6||_2',
          gain_first='prediction at observation+0.2s',gain_last='prediction at observation+0.3s',
          gain_actual='measured q6 after completing two targets, relative to measured nominal completion',
          contraction='gain < 1 is local perturbation contraction, not demonstrated full-task recovery',
          rejected='not executed; excluded from actual contraction denominator, retained in all prediction metrics'))
    save(OUT/'D10/summary.json',summary)
    return rows


def plots(rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    d8=read(OUT/'D8/summary.json');r8=list(csv.DictReader((OUT/'D8/per_observation.csv').open()))
    fig,ax=plt.subplots(1,2,figsize=(12,4))
    for scene in ['S0','S1','S2']:
        rr=[r for r in r8 if r['scene']==scene and r['initial_hold']=='True']
        ax[0].scatter([float(r['remaining_to_approach_s']) for r in rr],[float(r['label_future_arm_rms_rad']) for r in rr],s=9,alpha=.4,label=scene)
    ax[0].set(xlabel='Seconds until Teacher approach request',ylabel='16-target arm RMS displacement (rad)',title='D8: same settled observation, changing future label');ax[0].legend()
    parts=['all','initial_hold','excluding_pre_approach'];values=[d8['errors']['all'][p]['arm_mae_rad'] for p in parts]
    ax[1].bar(['All','Initial stationary','Exclude initial wait'],values,color=['#2878b5','#d64b40','#42a56a'])
    ax[1].set(ylabel='Arm MAE over valid future targets (rad)',title='Fixed checkpoint: evaluation masks only')
    for a in ax:a.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'D8/ambiguity.png',dpi=160);plt.close(fig)
    # A representative pair selected by largest GT discrepancy in S0_00, not an accuracy gate.
    pairs=list(csv.DictReader((OUT/'D8/near_observation_pairs.csv').open()));pair=max([r for r in pairs if r['kind']=='within_initial' and r['episode_a']=='S0_00'],key=lambda r:float(r['chunk_arm_rms_rad']))
    s=np.load(TEACHER/'steps.npz');pred=np.load(OUT/'D8/S0_00.npz')['prediction'];fig,ax=plt.subplots(figsize=(8,4))
    for side,color in [('a','#2878b5'),('b','#d64b40')]:
        i=int(pair['step_'+side]);base=s['qg_actual'][i,:6];t=s['t_obs'][i]-read(TEACHER/'metadata.json')['ready_sim']
        ax.plot(np.arange(1,17)*.1,np.linalg.norm(s['action'][i,:,:6]-base,axis=1),color=color,label=f'GT @ {t:.3f}s')
        ax.plot(np.arange(1,17)*.1,np.linalg.norm(pred[i,:,:6]-base,axis=1),'--',color=color,label=f'Prediction @ {t:.3f}s')
    ax.set(xlabel='Future horizon (s)',ylabel='Arm target displacement L2 (rad)',title='D8: near-identical observations, conflicting action chunks');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'D8/conflicting_chunks.png',dpi=160);plt.close(fig);save(OUT/'D8/example_pair.json',pair)
    r9=list(csv.DictReader((OUT/'D9/conditions.csv').open()));fig,axes=plt.subplots(1,2,figsize=(12,4));summary={}
    for ax,name in zip(axes,['E0','E1']):
        representative=[]
        for condition in ['baseline','Q_only','G_only','Q_plus_G']:
            r=min([r for r in r9 if r['run']==name and r['condition']==condition],key=lambda r:abs(float(r['t_s'])-7.5));representative.append(r)
        summary[name]=representative
        ax.bar(['Teacher','Q only','G only','Q+G'],[float(r['min_cube_distance_mm']) for r in representative],color=['#2878b5','#d64b40','#ef9b22','#b44bba'])
        ax.axhline(20,color='gray',linestyle='--');ax.set(title=name+' near 7.5s, Teacher RGB held fixed',ylabel='Minimum future cube distance (mm)');ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(OUT/'D9/separate_q_g.png',dpi=160);plt.close(fig);save(OUT/'D9/representatives.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(13,4))
    for ax,source,key in [(axes[0],'offline','gain_first'),(axes[1],'matched','gain_actual')]:
        for anchor in sorted({r['anchor'] for r in rows if r['source']==source}):
            vals=[]
            for joint in range(1,7):
                rr=[r[key] for r in rows if r['source']==source and r['anchor']==anchor and r['joint']==joint and r.get(key) is not None]
                vals.append(np.median(rr) if rr else np.nan)
            ax.plot(range(1,7),vals,'o-',label=f'{anchor:g}s')
        ax.set_yscale('log');ax.axhline(1,color='gray',linestyle='--');ax.set(xticks=range(1,7),xlabel='Perturbed arm joint',ylabel='Median perturbation gain',title='Offline first target' if source=='offline' else 'Gazebo actual, completed K=2 only')
        ax.grid(alpha=.2);ax.legend(title='Teacher anchor')
    fig.tight_layout();fig.savefig(OUT/'D10/recovery_gain.png',dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-inference',action='store_true');args=p.parse_args()
    rows=recovery_analysis(args.verify_inference);plots(rows)
    print('Result summaries and plots complete',flush=True)


if __name__=='__main__':main()
