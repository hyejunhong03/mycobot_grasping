#!/usr/bin/env python3
"""D6: reproduce unchanged z=0 policy on sealed Teacher and closed-loop inputs.

No ROS execution, data collection, fitting, or action modification. Inference is
cached separately from FK/plot analysis to make report revisions inexpensive.
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vla.data.alignment import interpolate
from vla.inference_worker import PolicyWorker
from vla.probe import square224
from m2_d5_analyze import A, TEACHER, geometry, interp, read, save, sha, trace

OUT = A/'m2_d6_patch_20261117'
CHECKPOINT = A/'m2_patch_matched/best.pt'
RUNS = A/'m2_e0_e1_patch_20261117'
EXPECTED_CHECKPOINT = '8f457e836762ad74cdbf2878c983bfcfd6ee0d80e504e331e9e44060817716a5'
H = np.arange(1, 17)*.1
T0 = read(TEACHER/'metadata.json')['ready_sim']
BOUND = {r['phase']: r['sim_s']-T0 for r in trace
         if r['event'] == 'request' and r['label'] == 'arm'}
PHASES = [('initial_hold', 0., BOUND['approach']),
          ('approach', BOUND['approach'], BOUND['descend']),
          ('descend', BOUND['descend'], next(r['sim_s']-T0 for r in trace
                                            if r['event']=='request' and r['phase']=='close')),
          ('grasp_close', next(r['sim_s']-T0 for r in trace
                               if r['event']=='request' and r['phase']=='close'), BOUND['lift'])]


def phase_at(t):
    if t < 0: return 'pre_ready'
    return next((name for name, a, b in PHASES if a <= t < b), 'later')


def sources():
    """Read causal sealed inputs. Hash each file actually used for inference/FK."""
    hashes = {}
    manifest = read(RUNS/'file_sha256.json')
    teacher_manifest = next(r for r in csv.DictReader((A/'m1_z20/manifest.csv').open())
                            if r['episode_id']=='S0_00')
    rgb_hash = hashlib.sha256()
    for image in sorted((TEACHER/'rgb').glob('*.png')):
        rgb_hash.update(bytes.fromhex(sha(image)))
    assert rgb_hash.hexdigest()==teacher_manifest['rgb_sequence_sha256']

    def register(path):
        digest = sha(path)
        hashes[str(path.relative_to(ROOT))] = digest
        if path.is_relative_to(RUNS):
            assert digest == manifest[str(path.relative_to(RUNS))], path
        if path.parent == TEACHER and path.name in ['steps.npz', 'signals.npz', 'metadata.json']:
            assert digest == teacher_manifest[path.stem+'_sha256'], path
        return digest

    register(CHECKPOINT)
    assert sha(CHECKPOINT) == EXPECTED_CHECKPOINT
    register(ROOT/'configs/vla/m2.yaml')
    datasets = {}
    for name in ['Teacher', 'E0', 'E1']:
        p = TEACHER if name=='Teacher' else RUNS/name/'rollout/S0_00'
        for file in ['metadata.json', 'signals.npz', 'evaluation/object.npy']:
            register(p/file)
        meta = read(p/'metadata.json')
        if name=='Teacher':
            register(p/'steps.npz'); register(p/'teacher_actions.jsonl')
            steps = np.load(p/'steps.npz')
            ids = np.flatnonzero((steps['t_obs'] >= T0) & (steps['t_obs'] < T0+BOUND['lift']))
            data = dict(t=steps['t_obs'][ids], qg=steps['qg_actual'][ids], step_id=ids,
                        desired=steps['action'][ids], desired_mask=steps['action_mask'][ids],
                        query=steps['action_time'][ids])
            assert data['desired_mask'].all()
            assert np.allclose(data['query'], data['t'][:, None]+H, atol=1e-10, rtol=0)
            images = [p/'rgb'/f'{steps["frame_index"][i]:06d}.png' for i in ids]
        else:
            register(p/'policy_commands.json'); register(p/'observations.json')
            commands = read(p/'policy_commands.json')
            observations = {r['t_obs']: r for r in read(p/'observations.json')}
            assert len(observations)==len(read(p/'observations.json'))
            data = dict(t=np.array([c['t_obs'] for c in commands]),
                        qg=np.array([c['qg_observed'] for c in commands]),
                        logged=np.array([c['predicted_chunk'] for c in commands]),
                        submitted=np.array(['execution' in c for c in commands]))
            images = [p/observations[c['t_obs']]['policy_rgb'] for c in commands]
            for c, image in zip(commands, images):
                assert sha(image)==observations[c['t_obs']]['policy_rgb_sha256']
        for image in images:
            register(image)
        datasets[name] = dict(path=p, meta=meta, images=images, **data)
    return datasets, hashes


def infer(datasets, hashes):
    import torch
    from vla.checkpoint import load
    _, ck = load(CHECKPOINT)
    norm = ck['contract']['normalization']['state']
    cfg = yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
    languages = {d['meta']['language'] for d in datasets.values()}
    assert len(languages)==1 and ck['visual_mode']=='patch'
    worker = PolicyWorker(CHECKPOINT, cfg['clip'], languages.pop())
    checks = {}
    try:
        for name, data in datasets.items():
            predictions = []
            for i, (image, qg) in enumerate(zip(data['images'], data['qg'])):
                bgr = cv2.imread(str(image)); assert bgr is not None
                if name=='Teacher': bgr = square224(bgr)
                assert bgr.shape==(224,224,3)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).transpose(2,0,1)
                state = qg[None].copy()
                state[:,:6] = (state[:,:6]-norm['mean'])/norm['std']
                request = worker.submit(rgb,state)
                started = time.monotonic()
                while not request.done():
                    if time.monotonic()-started>10: raise TimeoutError(name)
                    time.sleep(.001)
                predictions.append(request.result())
                if i%100==0: print(f'{name}: {i+1}/{len(data["t"])}',flush=True)
            pred = np.array(predictions)
            assert pred.shape==(len(data['t']),16,7) and np.isfinite(pred).all()
            if name!='Teacher':
                delta = np.abs(pred-data['logged'])
                checks[name] = dict(chunks=len(pred), max_arm_abs_rad=float(delta[:,:,:6].max()),
                                    max_g_abs=float(delta[:,:,6].max()), tolerance=1e-5)
                assert delta.max()<1e-5, checks[name]
            np.savez_compressed(OUT/f'{name}_inference.npz', prediction=pred,
                                **{k:v for k,v in data.items() if isinstance(v,np.ndarray)})
    finally:
        worker.close()
    assert worker.before==worker.after
    assert sha(CHECKPOINT)==EXPECTED_CHECKPOINT
    save(OUT/'inference_integrity.json',dict(checkpoint_sha256=EXPECTED_CHECKPOINT,
        replay=checks, frozen_clip_tensors=len(worker.before), clip_before=worker.before,
        clip_after=worker.after, all_clip_tensors_unchanged=True, inputs=hashes,
        torch_version=torch.__version__, latent='z=0', training=False,
        phase_intervals=PHASES))


def shaped_geometry(qg):
    shape=qg.shape[:-1]
    return {k:v.reshape(*shape,*v.shape[1:]) for k,v in geometry(qg.reshape(-1,7)).items()}


def first_time(condition):
    ii=np.flatnonzero(condition)
    return float(H[ii[0]]) if len(ii) else None


def metrics(qg, geo, current, cube):
    distance=np.linalg.norm(geo['tcp']-cube[None],axis=-1)*1000
    return dict(min_z_mm=float(geo['tcp'][:,2].min()*1000),
        descent_mm=float((current['tcp'][2]-geo['tcp'][:,2].min())*1000),
        arm_only_descent_mm=float((current['fixed'][2]-geo['fixed'][:,2].min())*1000),
        end_height_change_mm=float((geo['tcp'][-1,2]-current['tcp'][2])*1000),
        min_cube_distance_mm=float(distance.min()), min_gap_mm=float(geo['gap'].min()*1000),
        close_onset_h_s=first_time(qg[:,6]<.98),
        grasp_width_h_s=first_time((geo['gap']>=.019)&(geo['gap']<=.0265)),
        distance_and_width_h_s=first_time((distance<=20)&(geo['gap']>=.019)&(geo['gap']<=.0265)))


def gripper_timing(ar):
    """Compare crossings only while the observed state has not crossed yet.

    A target event outside the 1.6 s window is censored, not a missed prediction.
    Event times use the common 0.1 s target grid, without interpolation claims.
    """
    result={}
    for name,condition in [('close_onset',lambda q,g:q[...,6]<.98),
                          ('grasp_width',lambda q,g:(g>=.019)&(g<=.0265))]:
        current=condition(ar['current_qg'],ar['current_gap'])
        pred=condition(ar['pred_qg'],ar['pred_gap'])
        actual=condition(ar['actual_qg'],ar['actual_gap'])
        rows=[];outside=[];censored=0
        for i in np.flatnonzero(~current):
            ph=first_time(pred[i]);ah=first_time(actual[i])
            if ah is None:
                censored+=1
                if ph is not None:outside.append(dict(t_s=ar['t'][i],pred_h_s=ph))
                continue
            rows.append(dict(t_s=ar['t'][i],pred_h_s=ph,actual_h_s=ah,
                             error_s=None if ph is None else ph-ah))
        errors=[r['error_s'] for r in rows if r['error_s'] is not None]
        result[name]=dict(eligible_windows=len(rows),predicted_crossings=len(errors),
            missed_within_horizon=len(rows)-len(errors),actual_event_outside_horizon=censored,
            predictions_when_actual_event_outside_horizon=outside,
            timing_mae_s=float(np.mean(np.abs(errors))),timing_bias_s=float(np.mean(errors)),
            max_abs_error_s=float(np.max(np.abs(errors))),events=rows)
    return result


def summarize(rows):
    out=dict(anchors=len(rows))
    keys=['pred_min_z_mm','pred_descent_mm','pred_arm_only_descent_mm',
          'pred_min_cube_distance_mm','pred_min_gap_mm',
          'actual_min_z_mm','actual_descent_mm','actual_arm_only_descent_mm',
          'actual_min_cube_distance_mm','tcp_error_actual_mean_mm','tcp_error_desired_mean_mm',
          'arm_error_desired_mean_rad','g_error_desired_mean']
    for key in keys:
        vals=[r[key] for r in rows if key in r and r[key] is not None]
        if vals:out[key]=dict(min=float(np.min(vals)),median=float(np.median(vals)),max=float(np.max(vals)),mean=float(np.mean(vals)))
    out['forecast_reach_20mm_count']=sum(r['pred_min_cube_distance_mm']<=20 for r in rows)
    out['forecast_distance_and_width_count']=sum(r['pred_distance_and_width_h_s'] is not None for r in rows)
    lowering=[r for r in rows if r.get('actual_arm_only_descent_mm',0)>=5]
    if lowering:
        out['teacher_lowering_at_least_5mm']=dict(n=len(lowering),
            predicted_down_count=sum(r['pred_arm_only_descent_mm']>0 for r in lowering),
            median_pred_over_actual_ratio=float(np.median([r['pred_arm_only_descent_mm']/r['actual_arm_only_descent_mm'] for r in lowering])),
            mean_abs_descent_error_mm=float(np.mean([abs(r['pred_arm_only_descent_mm']-r['actual_arm_only_descent_mm']) for r in lowering])))
    return out


def analyze(datasets):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[]; arrays={}; phase_summary={}; representatives={}
    for name,data in datasets.items():
        print('FK analysis:',name,flush=True)
        cached=np.load(OUT/f'{name}_inference.npz')
        assert np.array_equal(cached['t'],data['t']) and np.array_equal(cached['qg'],data['qg'])
        pred=cached['prediction']; pg=shaped_geometry(pred); cg=shaped_geometry(data['qg'])
        t=data['t']-data['meta']['ready_sim']
        obj=np.load(data['path']/'evaluation/object.npy')
        assert data['t'].min()>=obj[0,0] and data['t'].max()<=obj[-1,0]
        cube=interp(data['t'],obj[:,0],obj[:,1:4])
        ar=dict(t=t,pred_qg=pred,current_qg=data['qg'],cube=cube,
                pred_tcp=pg['tcp'],pred_fixed=pg['fixed'],pred_gap=pg['gap'],
                current_tcp=cg['tcp'],current_fixed=cg['fixed'],current_gap=cg['gap'])
        if name=='Teacher':
            j=np.load(data['path']/'signals.npz')['joints']
            actual,valid=interpolate(j[:,0],j[:,3:10],data['query'],.02)
            assert valid.all()
            ag=shaped_geometry(actual);dg=shaped_geometry(data['desired'])
            ar.update(actual_qg=actual,desired_qg=data['desired'],actual_tcp=ag['tcp'],
                      desired_tcp=dg['tcp'],actual_gap=ag['gap'],desired_gap=dg['gap'],actual_fixed=ag['fixed'])
        group=[]
        for i,elapsed in enumerate(t):
            current={k:v[i] for k,v in cg.items()}
            row=dict(dataset=name,anchor_index=i,t_s=float(elapsed),phase=phase_at(elapsed),
                     current_z_mm=float(cg['tcp'][i,2]*1000),current_g=float(data['qg'][i,6]),
                     submitted=None if name=='Teacher' else bool(data['submitted'][i]))
            for key,value in metrics(pred[i],{k:v[i] for k,v in pg.items()},current,cube[i]).items():row['pred_'+key]=value
            if name=='Teacher':
                for label,q,geo in [('actual',actual,ag),('desired',data['desired'],dg)]:
                    for key,value in metrics(q[i],{k:v[i] for k,v in geo.items()},current,cube[i]).items():row[label+'_'+key]=value
                    row['tcp_error_'+label+'_mean_mm']=float(np.linalg.norm(pg['tcp'][i]-geo['tcp'][i],axis=-1).mean()*1000)
                row['arm_error_desired_mean_rad']=float(np.abs(pred[i,:,:6]-data['desired'][i,:,:6]).mean())
                row['g_error_desired_mean']=float(np.abs(pred[i,:,6]-data['desired'][i,:,6]).mean())
            rows.append(row);group.append(row)
        phase_summary[name]={phase:summarize([r for r in group if r['phase']==phase])
                             for phase in ['pre_ready','initial_hold','approach','descend','grasp_close','later']
                             if any(r['phase']==phase for r in group)}
        phase_summary[name]['all']=summarize(group)
        representatives[name]={str(target):group[int(np.argmin(abs(t-target)))] for target in [4.,6.1,7.5,8.7,10.]}
        arrays[name]=ar
        np.savez_compressed(OUT/f'{name}_geometry.npz',**ar)
    save(OUT/'gripper_timing.json',gripper_timing(arrays['Teacher']))
    ta=arrays['Teacher'];hold_ids=np.flatnonzero(ta['t']+H[-1]<BOUND['approach'])
    save(OUT/'initial_hold_check.json',dict(full_horizon_before_approach_count=len(hold_ids),
        teacher_anchors=[dict(t_s=ta['t'][i],
            actual_height_span_mm=np.ptp(ta['actual_tcp'][i,:,2])*1000,
            predicted_lowering_mm=(ta['current_tcp'][i,2]-ta['pred_tcp'][i,:,2].min())*1000,
            first_selected_target_tcp_error_mm=np.linalg.norm(ta['pred_tcp'][i,1]-ta['actual_tcp'][i,1])*1000)
            for i in hold_ids],
        initial_closed_vs_teacher={name:dict(
            observation_elapsed_s=ar['t'][0],
            max_observed_arm_difference_rad=np.max(abs(ar['current_qg'][0,:6]-ta['current_qg'][0,:6])),
            max_forecast_arm_difference_rad=np.max(abs(ar['pred_qg'][0,:,:6]-ta['pred_qg'][0,:,:6])))
            for name,ar in arrays.items() if name!='Teacher'}))
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/'per_anchor.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    save(OUT/'summary.json',dict(phases=phase_summary,representatives=representatives,
        definitions=dict(horizon_s=H.tolist(),cube='centre at observation, fixed during forecast; evaluation only',
        tcp='mesh pad midpoint at predicted gripper angle',arm_only='pad midpoint fixed at Teacher close width',
        phase='Teacher request boundaries; E0/E1 same elapsed windows, not inferred policy phase',
        descent='current z minus minimum of 16 future target z; positive is down',
        close_onset='first future g < 0.98; already-closing current states must be distinguished',
        joint_reach_width='distance<=20 mm and gap in [19,26.5] mm at same future sample; no stability/execution guarantee',
        sample='S0_00 is a training episode; no held-out generalization claim')))
    colors={'Teacher':'#2878b5','E0':'#d64b40','E1':'#ef9b22'}
    fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
    for name,ar in arrays.items():
        rr=[r for r in rows if r['dataset']==name];t=ar['t'];color=colors[name]
        for ax,key in zip(axes.flat,['current_z_mm','pred_min_z_mm','pred_descent_mm',
                                   'pred_arm_only_descent_mm','pred_min_cube_distance_mm','pred_min_gap_mm']):
            ax.plot(t,[r[key] for r in rr],label=name,color=color,linewidth=1.4)
        if name=='Teacher':
            for ax,key in [(axes[0,1],'actual_min_z_mm'),(axes[1,0],'actual_descent_mm'),
                           (axes[1,1],'actual_arm_only_descent_mm'),(axes[2,0],'actual_min_cube_distance_mm'),(axes[2,1],'actual_min_gap_mm')]:
                ax.plot(t,[r[key] for r in rr],'k--',label='Teacher actual future',linewidth=1)
    titles=['Observed TCP height (mm)','Minimum future TCP height (mm)',
            'Forecast lowering, dynamic TCP (mm)','Forecast lowering, fixed TCP / arm only (mm)',
            'Minimum future cube distance (mm)','Minimum future gripper gap (mm)']
    for ax,title in zip(axes.flat,titles):
        ax.set_title(title);ax.set_xlim(0,11.1);ax.grid(alpha=.2)
        for _,a,b in PHASES[1:]:ax.axvline(a,color='gray',alpha=.35,linewidth=.8)
    axes[2,0].axhline(20,color='gray',linestyle=':');axes[2,1].axhline(26.5,color='gray',linestyle=':')
    for ax in axes[-1]:ax.set_xlabel('Observation time since ready (s)')
    axes[0,1].legend(fontsize=8);fig.suptitle('D6: same checkpoint, z=0, 16 targets / 1.6 s horizon')
    fig.tight_layout();fig.savefig(OUT/'d6_phase_comparison.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(14,10))
    for col,target in enumerate([6.1,7.5,8.7]):
        for name,ar in arrays.items():
            i=int(np.argmin(abs(ar['t']-target)));color=colors[name]
            axes[0,col].plot(H,ar['pred_tcp'][i,:,2]*1000,color=color,label=f'{name} @ {ar["t"][i]:.3f}s')
            axes[1,col].plot(H,np.linalg.norm(ar['pred_tcp'][i]-ar['cube'][i],axis=-1)*1000,color=color)
            axes[2,col].plot(H,ar['pred_gap'][i]*1000,color=color)
            if name=='Teacher':
                axes[0,col].plot(H,ar['actual_tcp'][i,:,2]*1000,'k--',label='Teacher actual')
                axes[0,col].plot(H,ar['desired_tcp'][i,:,2]*1000,'k:',label='Teacher desired')
                axes[1,col].plot(H,np.linalg.norm(ar['actual_tcp'][i]-ar['cube'][i],axis=-1)*1000,'k--')
                axes[2,col].plot(H,ar['actual_gap'][i]*1000,'k--')
        axes[0,col].set_title(f'Nearest observation to {target}s');axes[0,col].legend(fontsize=8)
        axes[1,col].axhline(20,color='gray',linestyle=':');axes[2,col].axhline(26.5,color='gray',linestyle=':')
        axes[2,col].set_xlabel('Future horizon (s)')
    for row,label in zip(axes,['TCP height (mm)','Cube distance (mm)','Gap (mm)']):
        row[0].set_ylabel(label)
        for ax in row:ax.grid(alpha=.2)
    fig.suptitle('D6 descend forecasts; closed-loop inputs differ from Teacher state')
    fig.tight_layout();fig.savefig(OUT/'d6_descend_horizons.png',dpi=160);plt.close(fig)
    print(json.dumps(phase_summary,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--reuse-inference',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=args.reuse_inference)
    datasets,hashes=sources()
    if args.reuse_inference:
        assert read(OUT/'inference_integrity.json')['inputs']==hashes
    else:infer(datasets,hashes)
    analyze(datasets)
    assert all(sha(ROOT/path)==digest for path,digest in hashes.items())
    save(OUT/'final_input_verification.json',dict(files=len(hashes),all_unchanged=True,checkpoint=EXPECTED_CHECKPOINT))


if __name__=='__main__':main()
