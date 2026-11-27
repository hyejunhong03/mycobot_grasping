"""Read-only timeline replay with real JointState updates; no Gazebo execution."""
import hashlib,json,sqlite3,sys
from pathlib import Path
from collections import Counter
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from vla.chunk_connection_c3 import verify
from vla.chunk_connection_c3b import DEFAULTS,deadline_gate,regenerate_fast
from vla.contracts import ContractError
A=ROOT/'experiments/vla/artifacts';OUT=A/'e4_c3b_20261125';BASE=A/'e4_c3_20261125/evaluation/C3/E4_s43'


def states(path,cfg):
    rows=[];g=cfg['gripper'];names=cfg['arm']['joints']+[g['joints'][0]]
    for db in sorted((path/'raw').glob('*.db3')):
        with sqlite3.connect(f'file:{db}?mode=ro',uri=True) as con:
            query='SELECT m.data FROM messages m JOIN topics t ON m.topic_id=t.id WHERE t.name=? ORDER BY m.timestamp,m.id'
            for (data,) in con.execute(query,(cfg['topics']['joints'],)):
                msg=deserialize_message(data,JointState);p=dict(zip(msg.name,msg.position));v=dict(zip(msg.name,msg.velocity))
                q=[p[n] for n in names];q[-1]=(q[-1]-g['closed_rad'])/(g['open_rad']-g['closed_rad'])
                rows.append([msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9,*q,*[v[n] for n in names]])
    rows=np.asarray(rows);return rows[np.argsort(rows[:,0],kind='stable')]


def run():
    OUT.mkdir(exist_ok=True);cases=[];gripper=[];traces={};sources={}
    required=sum(DEFAULTS[k] for k in ['planning_budget_sim_s','rebuild_budget_sim_s','validation_dispatch_budget_sim_s'])
    for path in sorted(BASE.iterdir()):
        if not (path/'metadata.json').exists():continue
        m=json.loads((path/'metadata.json').read_text());cfg=m['contract'];c=json.loads((path/'policy_commands.json').read_text())[0]
        hist=states(path,cfg);traces[path.name]=hist
        def state_at(t):
            k=np.searchsorted(hist[:,0],t,side='right')-1
            if k<0 or t-hist[k,0]>.02:raise ContractError('replay_feedback_gap')
            return hist[k,1:8],hist[k,8:15]
        seed=c['connection'];begin=c['post_inference_sim'];stamp=c['t_obs']
        if seed['ok']:
            qa,va=state_at(begin)
            seed['plan_anchor']=dict(sim_s=begin,qg=qa.tolist(),velocity=va.tolist())
        for delay in [.005,.020,.028,.040,.060,.080]:
            row=dict(condition=path.name,planning_delay_sim_s=delay,rebuild_delay_sim_s=.002,verification_delay_sim_s=.002,
                     initial_age_s=begin-stamp,eligible=False,ready=False)
            try:
                deadline_gate(stamp,begin,.1,required);row['eligible']=True
                if not seed['ok']:raise ContractError(seed['reason'])
                refresh=begin+delay
                deadline_gate(stamp,refresh,.1,DEFAULTS['rebuild_budget_sim_s']+DEFAULTS['validation_dispatch_budget_sim_s'])
                q,v=state_at(refresh);new=regenerate_fast(seed,q,refresh,v,cfg)
                final=refresh+.002
                deadline_gate(stamp,final,.1,DEFAULTS['validation_dispatch_budget_sim_s'])
                q,v=state_at(final)
                verify(new['actions'],new['times'],q,final,v,new['velocities'],cfg)
                dispatch=final+.002;qd,vd=state_at(dispatch)
                if dispatch-stamp>.1 or new['times'][0]<=dispatch:raise ContractError('replay_expired_at_dispatch')
                if np.max(abs(qd-q))>1e-4 or np.max(abs(vd-v))>1e-3:raise ContractError('replay_dispatch_state_changed')
                row.update(ready=True,dispatch_sim=dispatch,first_internal_sim=new['times'][0],act_times_preserved=True,
                    observation_age_at_dispatch_s=dispatch-stamp)
            except ContractError as exc:row['reason']=str(exc)
            cases.append(row)
        # Read measured velocities; never replace them with position differences.
        end=json.loads((path/'result.json').read_text())['execution']['failure']['sim_s']
        window=hist[(hist[:,0]>=m['ready_sim']-.5)&(hist[:,0]<=end)]
        z=np.load(path/'signals.npz');controller=z['gripper'];cw=controller[(controller[:,0]>=m['ready_sim']-.5)&(controller[:,0]<=end)]
        drive=cfg['gripper']['closed_rad']+window[:,7]*(cfg['gripper']['open_rad']-cfg['gripper']['closed_rad'])
        unique=np.r_[True,np.diff(window[:,0])>0];ww=window[unique];d=drive[unique]
        finite_diff=np.diff(d)/np.diff(ww[:,0])
        gripper.append(dict(condition=path.name,window_start=float(window[0,0]),window_end=float(window[-1,0]),
            samples=len(window),command_drive_min=float(cw[:,3].min()),command_drive_max=float(cw[:,3].max()),
            actual_drive_min=float(drive.min()),actual_drive_max=float(drive.max()),
            g_min=float(window[:,7].min()),g_max=float(window[:,7].max()),
            measured_drive_velocity_min=float(window[:,14].min()),measured_drive_velocity_max=float(window[:,14].max()),
            position_difference_velocity_min=float(finite_diff.min()),position_difference_velocity_max=float(finite_diff.max()),
            outside_outward_samples=int(np.sum((window[:,7]>1)&(window[:,14]>0))),
            contacts_during_policy_window=len(json.loads((path/'contacts.json').read_text())),policy_goals_sent=0))
        for f in [path/'metadata.json',path/'policy_commands.json',path/'signals.npz',path/'contacts.json',path/'result.json',*list((path/'raw').glob('*.db3'))]:
            sources[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
    np.savez_compressed(OUT/'readiness_states.npz',**traces)
    for f in ['vla/chunk_connection_c3b.py','vla/chunk_connection_c3.py','experiments/vla/e4_c3b_readiness.py']:
        sources[f]=hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
    report=dict(cases=cases,summary=dict(total=len(cases),eligible=sum(r['eligible'] for r in cases),ready=sum(r['ready'] for r in cases),
        reasons=dict(Counter(r.get('reason','ready') for r in cases))),gripper=gripper,sources=sources,
        caveat='Recorded-state time injection, not fresh ACT inference or a closed-loop success estimate. Rebuild 2ms and final checks 2ms are explicit injected delays, not a real-time guarantee.')
    (OUT/'readiness.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report['summary'],indent=2))
    print(json.dumps(gripper,indent=2))


if __name__=='__main__':run()
