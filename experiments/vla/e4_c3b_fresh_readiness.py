"""Fresh RGB/state inference replay before any C3b Gazebo pilot.

Unlike frozen-prediction replay, each selected recorded RGB is paired with its
timestamped state and receives a NEW checkpoint inference. Simulated stage costs
are explicit stress-test inputs, not measurements of online real-time behavior.
"""
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
import cv2,numpy as np,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from vla.checkpoint import load
from vla.inference_worker import PolicyWorker
from vla.probe import square224
from vla.contracts import ChunkGate,ContractError
from vla.chunk_connection_c3 import connect_c3,verify
from vla.chunk_connection_c3b import DEFAULTS,deadline_gate,regenerate,regenerate_fast,batch_forward_positions
from vla.connection_audit import inspect
from mycobot_280_gazebo.kinematics import CHAIN
A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_c3b_20261125';BASE=A/'e4_c3_20261125/evaluation/C3/E4_s43'


def run(reuse=False,diagnose=False,refine=False):
    history=np.load(OUT/'readiness_states.npz');cfg=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text())
    language=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text())['instruction']
    ckpath=A/'e4_combined_20261124/models/E4_s43/step_24000.pt';model,ck=load(ckpath);del model
    norm=ck['contract']['normalization']['state'];rows=[];sources={};worker=None
    checkpoint_sha=hashlib.sha256(ckpath.read_bytes()).hexdigest()
    destination=A/'e4_c3b_r1_20261125' if refine else OUT
    destination.mkdir(exist_ok=True)
    required=sum(DEFAULTS[k] for k in ['planning_budget_sim_s','rebuild_budget_sim_s','validation_dispatch_budget_sim_s'])
    try:
        for condition in history.files:
            path=BASE/condition;m=json.loads((path/'metadata.json').read_text());robot=m['contract'];hist=history[condition]
            frames=list(csv.DictReader((path/'frames.csv').open()))
            frames=[f for f in frames if m['ready_sim']-.10<=float(f['stamp'])<=m['ready_sim']+.20][:3]
            def state_at(t):
                k=np.searchsorted(hist[:,0],t,side='right')-1
                if k<0 or t-hist[k,0]>.02:raise ContractError('replay_state_gap')
                return hist[k,1:8],hist[k,8:15]
            for f in frames:
                stamp=float(f['stamp']);received=float(f['received_sim'])
                # Observation q/g is interpolated at RGB timestamp, no future input.
                obs=np.array([np.interp(stamp,hist[:,0],hist[:,j]) for j in range(1,8)])[None]
                state=obs.copy();state[:,:6]=(state[:,:6]-norm['mean'])/norm['std']
                image_path=path/f['filename'];rgb=cv2.cvtColor(square224(cv2.imread(str(image_path))),cv2.COLOR_BGR2RGB).transpose(2,0,1)
                sources[str(image_path.relative_to(ROOT))]=hashlib.sha256(image_path.read_bytes()).hexdigest()
                cache=OUT/'prediction_cache'/condition/f"{f['index']}.json"
                identity=dict(checkpoint_sha256=checkpoint_sha,rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),normalized_state=state.tolist())
                if reuse and cache.exists():
                    cached=json.loads(cache.read_text());assert cached['identity']==identity
                    prediction=np.asarray(cached['prediction']);inference_wall=cached['compute_wall_s']
                else:
                    if worker is None:worker=PolicyWorker(ckpath,cfg['clip'],language)
                    req=worker.submit(rgb,state,OUT/'fresh_inputs'/condition/f"{f['index']}.png")
                    end=time.monotonic()+10
                    while not req.done():
                        if time.monotonic()>end:raise RuntimeError('Fresh inference timeout')
                        time.sleep(.001)
                    prediction=req.result();inference_wall=req.reply['compute_wall_s']
                    cache.parent.mkdir(parents=True,exist_ok=True)
                    cache.write_text(json.dumps(dict(identity=identity,prediction=prediction.tolist(),compute_wall_s=inference_wall),indent=2))
                sources[str(cache.relative_to(ROOT))]=hashlib.sha256(cache.read_bytes()).hexdigest()
                for delay in [.010,.025,.040]:
                    row=dict(condition=condition,frame_index=int(f['index']),t_obs=stamp,
                        inference_wall_s=inference_wall,injected_inference_sim_s=.015,
                        planning_delay_sim_s=delay,rebuild_delay_sim_s=.010 if refine else .002,
                        validation_delay_sim_s=.004 if refine else .002,ready=False)
                    stage='deadline_gate';plan=None;audit={};q=None;v=None;check_time=None
                    try:
                        begin=received+.015;deadline_gate(stamp,begin,.1,required)
                        actions,times,indices=ChunkGate('replay').select(prediction,stamp,begin,'replay',0,robot)
                        stage='initial_plan';q,v=state_at(begin);check_time=begin;plan=connect_c3(actions,times,q,begin,v,robot)
                        if not plan['ok']:raise ContractError(plan['reason'])
                        plan['plan_anchor']=dict(sim_s=begin,qg=q.tolist(),velocity=v.tolist())
                        now=begin+delay;stage='post_plan_deadline';deadline_gate(stamp,now,.1,.030)
                        stage='boundary_rebuild';q,v=state_at(now);check_time=now
                        rebuild_started=time.monotonic()
                        if refine:
                            plan=regenerate(plan,q,now,v,robot)
                            plan['plan_anchor']=dict(sim_s=now,qg=q.tolist(),velocity=v.tolist())
                        else:plan=regenerate_fast(plan,q,now,v,robot,audit=audit)
                        row['rebuild_compute_wall_s']=time.monotonic()-rebuild_started
                        final=now+row['rebuild_delay_sim_s'];stage='final_validation';deadline_gate(stamp,final,.1,.010);q,v=state_at(final);check_time=final
                        if refine:
                            final_started=time.monotonic();plan=regenerate_fast(plan,q,final,v,robot,audit=audit)
                            row['final_rebuild_compute_wall_s']=time.monotonic()-final_started
                        curve,ex=verify(plan['actions'],plan['times'],q,final,v,plan['velocities'],robot)
                        samples=curve(np.linspace(0,plan['times'][-1]-final,int(np.ceil((plan['times'][-1]-final)/.01))+1))
                        xyz=batch_forward_positions(samples[:,:6],CHAIN)
                        if (xyz<cfg['rollout']['workspace_min_m']).any() or (xyz>cfg['rollout']['workspace_max_m']).any():raise ContractError('replay_workspace_limit')
                        stage='dispatch';dispatch=final+row['validation_delay_sim_s'];qd,vd=state_at(dispatch)
                        if dispatch-stamp>.1 or plan['times'][0]<=dispatch:raise ContractError('replay_dispatch_expired')
                        if np.max(abs(qd-q))>1e-4 or np.max(abs(vd-v))>1e-3:raise ContractError('replay_dispatch_state_changed')
                        row.update(ready=True,age_at_dispatch_s=dispatch-stamp,first_internal_sim=plan['times'][0],dispatch_sim=dispatch,
                            connection=plan,validation_anchor=dict(sim_s=final,qg=q.tolist(),velocity=v.tolist()))
                    except ContractError as exc:
                        row['reason']=str(exc);row['failure_stage']=stage
                        if diagnose and q is not None:
                            candidate=audit.get('candidate',plan) if stage=='boundary_rebuild' or (refine and stage=='final_validation') else plan
                            row['diagnostic']=inspect(candidate,q,check_time,v,robot)
                            row['state_at_failure']=dict(sim_s=check_time,qg=q.tolist(),velocity=v.tolist())
                    rows.append(row)
            print(condition,'fresh observations checked',flush=True)
    finally:
        if worker is not None:worker.close()
    assert worker is None or worker.before==worker.after
    for file in ['vla/chunk_connection_c3b.py','vla/chunk_connection_c3.py','vla/connection_audit.py','experiments/vla/e4_c3b_fresh_readiness.py']:
        sources[file]=hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
    summary=dict(total=len(rows),ready=sum(r['ready'] for r in rows),conditions_ready=sorted({r['condition'] for r in rows if r['ready']}))
    (destination/('failure_analysis.json' if diagnose else 'fresh_readiness.json')).write_text(json.dumps(dict(summary=summary,rows=rows,sources=sources,
        checkpoint_sha256=checkpoint_sha,clip_unchanged=True,
        scope='New inference on recorded frames + real recorded state updates + injected timing; not live closed-loop success.'),indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reuse',action='store_true');p.add_argument('--diagnose',action='store_true');p.add_argument('--refine',action='store_true');a=p.parse_args()
    run(a.reuse,a.diagnose,a.refine)
