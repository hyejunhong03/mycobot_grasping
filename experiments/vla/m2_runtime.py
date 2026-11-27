"""Observed-state guarded M2 runtime, shared by policy and Teacher execution tests."""
import bisect,json,time
from collections import deque
from pathlib import Path
import cv2,numpy as np,rclpy
from gazebo_msgs.msg import ContactsState
from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy
from sensor_msgs.msg import JointState
from rclpy.executors import SingleThreadedExecutor
from m1_collect import Collector,save,score,ROOT
from vla.contracts import ChunkGate,ContractError,validate_motion
from vla.runtime import observation_ready,measured_state_reason,append_failure
from vla.data.alignment import interpolate,desired
from vla.probe import square224,sha256
from vla.ros_executor import goal
from vla.ros_stream import StreamingExecutor
from vla.remote_recording import RemoteRecorder
from mycobot_280_gazebo.kinematics import forward


class LearnedCollector(Collector):
    def __init__(self,*args):
        self.monitor=False;self.fault=None;self.contacts=[];self.control_joint=None;self.control_rows=deque(maxlen=1000);self.control_executor=None
        super().__init__(*args,sensor_qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
        for side in ('left','right'):
            self.create_subscription(ContactsState,'/contact/gripper_'+side+'1',lambda m,s=side:self.contact(m,s),qos_profile_sensor_data)
    def make_recorder(self,path):
        recorder=RemoteRecorder(path,self.cfg);self.spin(.02);return recorder
    def receive(self,key,msg):
        super().receive(key,msg)
        if key=='joints':self.feedback(msg)
    def contact(self,m,side):
        if self.monitor and m.states:
            self.contacts.append(dict(side=side,stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9,receipt_sim=self.sim,
                states=[dict(collision1=s.collision1_name,collision2=s.collision2_name,depths=list(s.depths)) for s in m.states]))
    def feedback(self,msg):
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if self.control_rows and stamp<=self.control_rows[-1][0]:return
        self.control_joint=msg;values=dict(zip(msg.name,msg.position));grip=self.cfg['gripper'];q=np.array([values[n] for n in self.cfg['arm']['joints']]+[(values[grip['joints'][0]]-grip['closed_rad'])/(grip['open_rad']-grip['closed_rad'])])
        self.control_rows.append([stamp,self.sim,time.monotonic(),*q])
        if self.monitor and self.fault is None:
            reason=measured_state_reason(q,self.cfg)
            if reason:
                self.fault=dict(reason=reason,sim_s=self.sim,state_stamp=stamp,qg=q.tolist(),joint_names=list(msg.name),positions=list(msg.position),velocities=list(msg.velocity))
                self.event('runtime_state_fault',detail=self.fault)
    def current(self):
        if self.monitor and self.control_rows:return np.array(self.control_rows[-1][3:10])
        return super().current()
    def check(self,stream):
        if self.fault:raise ContractError(self.fault['reason'])
        if self.gate.reset_required:raise ContractError('clock_reset_restart_required')
        failure=stream.failure()
        if failure:raise ContractError('controller_'+failure)
    def spin_control_once(self,timeout_sec=.002):
        if self.control_executor is None:rclpy.spin_once(self,timeout_sec=timeout_sec)
        else:self.control_executor.spin_once(timeout_sec=timeout_sec)
    def wait_checked(self,predicate,timeout,stream,reason):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            self.spin_control_once();self.check(stream)
            if predicate():return
        raise ContractError(reason)
    def wait_completed_chunk(self,tx,last_target_sim,stream):
        # Keep processing feedback and controller failures throughout the wait.
        # Both the target timestamp and paired controller results are required.
        self.wait_checked(lambda:self.sim>=last_target_sim and tx.terminal(),5,stream,'chunk_completion_timeout')
    def velocity(self):
        msg=self.control_joint;v=dict(zip(msg.name,msg.velocity));names=self.cfg['arm']['joints']+[self.cfg['gripper']['joints'][0]]
        if any(n not in v for n in names):raise ContractError('missing_actual_velocity')
        return np.array([v[n] for n in names])
    def observation(self,last,stream,runtime):
        aligned=[None];begin=time.monotonic();start=self.sim
        def ready():
            if not self.samples['rgb'] or self.recorder is None:return False
            frame=self.samples['rgb'][-1];stamp=frame['stamp']
            if not observation_ready(stamp,frame['received_sim'],self.sim,last,self.cfg['timing']['max_image_age_s']):return False
            rows=self.control_rows
            if len(rows)<2 or rows[-1][0]<stamp:return False
            right=max(1,bisect.bisect_left(rows,stamp,key=lambda r:r[0]));joints=np.asarray([rows[right-1],rows[right]])
            if len(joints)!=2 or np.any(joints[:,0]>self.sim) or np.any(joints[:,1]>self.sim):return False
            values,valid=interpolate(joints[:,0],joints[:,3:10],np.array([stamp]),.02)
            if not valid[0]:return False
            aligned[0]=values;return True
        self.wait_checked(ready,runtime['fresh_observation_timeout_wall_s'],stream,'fresh_observation_timeout')
        frame=dict(self.samples['rgb'][-1]);m=self.latest['rgb'];decision=self.sim
        self.gate.observation(frame['stamp'],frame['received_sim'],decision,self.cfg['timing']['max_image_age_s'])
        return m,frame,aligned[0],dict(wait_wall_s=time.monotonic()-begin,wait_sim_s=self.sim-start,age_s=decision-frame['stamp'])
    def learned(self,path,scene,policy,encoder,checkpoint,cfg):
        path=Path(path).expanduser().resolve()
        runtime=cfg['execution'];teacher=cfg.get('_teacher',False);mode='teacher' if teacher else checkpoint['visual_mode'];stream=StreamingExecutor(self,self.cfg)
        if not stream.ready():raise RuntimeError('Controller servers unavailable')
        norm=checkpoint['contract']['normalization']
        self.monitor=False;self.fault=None;self.contacts=[]
        meta=self.prepare(path,scene,'runtime_'+mode);reference_path=ROOT/'experiments/vla/artifacts/m1_z20/episodes'/f'{scene}_00';reference=json.loads((reference_path/'metadata.json').read_text())
        expected_initial=cfg.get('_initial_reference_qg',reference['initial_qg'])
        if np.max(np.abs(np.array(meta['initial_qg'])[:6]-np.array(expected_initial)[:6]))>cfg['rollout']['max_initial_arm_error_rad']:raise RuntimeError('Initial pose mismatch')
        meta.update(split='execution_validation' if teacher else 'overfit_rollout',purpose=cfg.get('_experiment_purpose','Unchanged checkpoint with revised executor'),expected_initial_qg=list(expected_initial),checkpoint_sha256=sha256(checkpoint['_path']),visual_mode=mode,execution_config=runtime,policy_input_allowlist=[] if teacher else ['rgb','language','qg_actual'])
        teacher_signals=np.load(reference_path/'signals.npz') if teacher else None
        self.control_executor=SingleThreadedExecutor();self.control_executor.add_node(self)
        self.gate=ChunkGate(path.name,last_clock=self.sim);self.monitor=True;records=[];obs_records=[];reason=None;failure=None;pending=None;stage='observation';last=-1.;next_prepare=self.sim
        budget=reference['terminal_hold_start']-reference['ready_sim'] if teacher else cfg['rollout']['budget_sim_s'];deadline=self.sim+budget;wall_deadline=time.monotonic()+240;latencies=[];worker=None
        c3b=runtime.get('connection') in ['C3b','C3bR1'];retry_budget=None
        if c3b:
            from vla.chunk_connection_c3b import RetryBudget,RefreshObservation
            from c3b_runtime import prepare as prepare_c3b
            retry_budget=RetryBudget(runtime['c3b'])
        def refresh_c3b(why,record=None):
            if record is not None:record.update(discarded=why,discard_sim=self.sim)
            self.event('c3b_refresh',reason=why,t_obs=stamp)
            retry_budget.refresh(why)
        try:
            while self.sim<deadline:
                if time.monotonic()>wall_deadline:raise ContractError('episode_wall_timeout')
                stage='replan_wait';pending=None
                self.wait_checked(lambda:self.sim>=next_prepare or self.sim>=deadline,2,stream,'replan_clock_timeout')
                if self.sim>=deadline:break
                stage='observation';m,frame,actual,observation=self.observation(last,stream,runtime);stamp=frame['stamp'];decision=self.sim;last=stamp
                observation.update(t_obs=stamp,received_sim=frame['received_sim'],decision_sim=decision);obs_records.append(observation)
                stage='inference';started=time.monotonic()
                if teacher:
                    queries=reference['ready_sim']+(stamp-meta['ready_sim'])+(np.arange(16)+1)*.1
                    end=min(teacher_signals['arm'][-1,0],teacher_signals['gripper'][-1,0]);queries=np.minimum(queries,end-.001)
                    prediction,valid,correction=desired(teacher_signals,queries,self.cfg,.06)
                    if not valid.all():raise ContractError('teacher_reference_gap')
                    # Same <=1e-4 numeric endpoint projection as sealed M1 replay.
                    if np.any((prediction[:,6]<-1e-4)|(prediction[:,6]>1.0001)):raise ContractError('teacher_gripper_range')
                    prediction[:,6]=np.clip(prediction[:,6],0,1)
                    observation['teacher_numeric_projection']=correction
                else:
                    bgr=np.frombuffer(m.data,np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3).copy()
                    if m.encoding=='rgb8':bgr=cv2.cvtColor(bgr,cv2.COLOR_RGB2BGR)
                    elif m.encoding!='bgr8':raise ContractError('image_encoding')
                    rgb=cv2.cvtColor(square224(bgr),cv2.COLOR_BGR2RGB).transpose(2,0,1);state=actual.copy();state[:,:6]=(state[:,:6]-norm['state']['mean'])/norm['state']['std']
                    observation['policy_rgb']=f'policy_rgb/{len(obs_records)-1:06d}.png'
                    worker=encoder.submit(rgb,state,path/observation['policy_rgb'])
                    self.wait_checked(worker.done,runtime['inference_timeout_wall_s'],stream,'inference_timeout');prediction=worker.result();observation['worker_compute_wall_s']=worker.reply['compute_wall_s']
                    observation['policy_rgb_sha256']=worker.reply['image_sha256']
                latency=time.monotonic()-started;latencies.append(latency)
                stage='feedback_refresh';refresh_started=time.monotonic()
                self.wait_checked(lambda:0<=self.sim-self.control_rows[-1][0]<=runtime['max_feedback_age_sim_s'],runtime['feedback_timeout_wall_s'],stream,'fresh_feedback_timeout')
                observation['feedback_wait_wall_s']=time.monotonic()-refresh_started;now=self.sim
                if now-stamp>self.cfg['timing']['max_image_age_s']:
                    if c3b:refresh_c3b('c3b_prediction_expired')
                    self.event('prediction_expired',t_obs=stamp,age_s=now-stamp);next_prepare=self.sim;continue
                stage='validation';selected,times,indices=self.gate.select(prediction,stamp,now,path.name,self.gate.epoch,self.cfg)
                record=dict(t_obs=stamp,decision_sim=decision,post_inference_sim=now,inference_s=latency,qg_observed=actual[0].tolist(),predicted_chunk=prediction.tolist(),selected_indices=indices.tolist(),absolute_times=times.tolist());records.append(record);pending=len(records)-1
                if not len(indices):record['hold']='no_future_targets';pending=None;continue
                current=self.current();velocity=self.velocity();start=now+runtime['header_lead_sim_s']
                record.update(header_start_sim=start,current_qg=current.tolist(),current_velocity=velocity.tolist(),state_stamp=self.control_rows[-1][0])
                connection=None
                if c3b:
                    try:selected,times,current,velocity,start,connection=prepare_c3b(self,selected,times,stamp,deadline,stream,record,cfg)
                    except RefreshObservation as exc:
                        refresh_c3b(str(exc),record);pending=None;next_prepare=self.sim;continue
                if runtime.get('connection') and not c3b:
                    from concurrent.futures import ThreadPoolExecutor
                    from vla.chunk_connection import connect,revalidate
                    if runtime['connection']=='C3':
                        from vla.chunk_connection_c3 import connect_c3,verify
                    planning_begin=time.monotonic()
                    original_times=times.copy()
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        if runtime['connection']=='C3':
                            future=pool.submit(connect_c3,selected,times,current,start,velocity,self.cfg)
                        else:future=pool.submit(connect,selected,times,current,start,velocity,self.cfg,runtime['connection'])
                        self.wait_checked(future.done,2.,stream,'connection_planning_timeout')
                        connection=future.result()
                    record['connection']=connection
                    record['connection_planning_wall_s']=time.monotonic()-planning_begin
                    record['original_absolute_times']=original_times.tolist()
                    if not connection['ok']:raise ContractError('connection_infeasible')
                    self.spin_control_once(0.)
                    self.check(stream)
                    start=self.sim;current=self.current();velocity=self.velocity()
                    if not 0<=start-self.control_rows[-1][0]<=runtime['max_feedback_age_sim_s']:raise ContractError('connection_stale_feedback')
                    if start-stamp>self.cfg['timing']['max_image_age_s']:raise ContractError('connection_observation_expired')
                    times=np.array(connection['times'])
                    act_times=np.array(connection.get('act_times',connection['times']))
                    if np.any(act_times-original_times>runtime['connection_max_delay_s']+1e-9):raise ContractError('connection_target_expired')
                    if times[-1]>deadline:raise ContractError('connection_episode_deadline')
                    record.update(header_start_sim=start,current_qg=current.tolist(),current_velocity=velocity.tolist(),state_stamp=self.control_rows[-1][0],absolute_times=times.tolist())
                    if runtime['connection']=='C3':
                        record['original_selected_actions']=selected.tolist()
                        selected=np.asarray(connection['actions'])
                        record['executed_actions']=selected.tolist()
                        curve,extremes=verify(selected,times,current,start,velocity,connection['velocities'],self.cfg)
                    else:curve,extremes=revalidate(selected,times,current,start,velocity,connection['velocities'],self.cfg)
                    connection['fresh_extrema']={k:v.tolist() for k,v in extremes.items()}
                    samples=curve(np.linspace(0.,times[-1]-start,max(2,int(np.ceil((times[-1]-start)/.01))+1)))
                    xyz=np.array([forward(q[:6])[:3,3] for q in samples])
                    if (xyz<cfg['rollout']['workspace_min_m']).any() or (xyz>cfg['rollout']['workspace_max_m']).any():raise ContractError('connection_workspace_limit')
                arm,fingers=validate_motion(selected,times,current,start,self.cfg,current_velocity=velocity)
                if c3b:
                    from vla.chunk_connection_c3b import batch_forward_positions
                    from mycobot_280_gazebo.kinematics import CHAIN
                    points=batch_forward_positions(arm,CHAIN)
                else:points=np.array([forward(q)[:3,3] for q in arm])
                if (points<cfg['rollout']['workspace_min_m']).any() or (points>cfg['rollout']['workspace_max_m']).any():raise ContractError('workspace_limit')
                drive=self.cfg['gripper']['closed_rad']+current[6]*(self.cfg['gripper']['open_rad']-self.cfg['gripper']['closed_rad'])
                goals=[goal(self.cfg[k]['joints'],values,times,start,initial=initial) for k,values,initial in zip(('arm','gripper'),(arm,fingers),(current[:6],drive*np.array(self.cfg['gripper']['multipliers'])))]
                if connection is not None:
                    slopes=np.asarray(connection['velocities']);mult=np.asarray(self.cfg['gripper']['multipliers'])
                    goals=[goal(self.cfg[k]['joints'],values,times,start,initial=initial,velocities=v,initial_velocity=iv)
                        for k,values,initial,v,iv in zip(('arm','gripper'),(arm,fingers),(current[:6],drive*mult),(slopes[:,:6],slopes[:,6,None]*mult),(velocity[:6],velocity[6]*mult))]
                    # Refresh clock immediately before dispatch. Do not silently send a stale anchor.
                    self.spin_control_once(0.);self.check(stream)
                    dispatch_reason=None
                    if self.sim-start>.005 or np.max(np.abs(self.current()-current))>1e-4:dispatch_reason='connection_dispatch_stale'
                    if c3b and self.sim-stamp>self.cfg['timing']['max_image_age_s']:dispatch_reason='c3b_dispatch_observation_expired'
                    if c3b and np.max(np.abs(self.velocity()-velocity))>1e-3:dispatch_reason='c3b_dispatch_velocity_changed'
                    if c3b and times[0]<=self.sim:dispatch_reason='c3b_dispatch_knot_expired'
                    if dispatch_reason:
                        if c3b:
                            refresh_c3b(dispatch_reason,record);pending=None;next_prepare=self.sim;continue
                        raise ContractError(dispatch_reason)
                    if c3b:record['c3b_dispatch_sim']=self.sim;record['c3b_dispatch_observation_age_s']=self.sim-stamp
                self.event('learned_chunk' if not teacher else 'teacher_chunk',command_index=pending,header_start_sim=start,t_obs=stamp,selected_indices=indices.tolist(),absolute_times=times.tolist(),current_qg=current.tolist(),current_velocity=velocity.tolist())
                stage='submission';tx=stream.submit(goals);record['transaction_index']=tx.index;pending=None
                if c3b:retry_budget.submitted()
                self.wait_checked(tx.accepted,1,stream,'controller_accept_timeout')
                if runtime['mode']=='complete_chunk':
                    stage='chunk_completion_wait'
                    self.wait_completed_chunk(tx,float(times[-1]),stream)
                    record['completion_sim']=self.sim;record['completion_qg']=self.current().tolist()
                    next_prepare=self.sim
                elif runtime['mode']=='sequential':self.wait_checked(tx.terminal,5,stream,'controller_result_timeout');next_prepare=self.sim
                else:next_prepare=max(now,min(now+runtime['max_replan_period_sim_s'],float(times[-1])-runtime['prepare_margin_sim_s']))
                if len(records)%50==0:print(f'RUNTIME {mode}/{scene} chunks={len(records)} elapsed={self.sim-meta["ready_sim"]:.2f}s',flush=True)
            stage='episode_stop'
        except (ContractError,TimeoutError,ValueError,RuntimeError) as exc:
            reason=str(exc);failure=append_failure(records,reason,stage,self.sim,pending);self.event('policy_abort',reason=reason,stage=stage,command_index=pending)
        finally:
            cancelled=stream.cancel_all()
            if encoder is not None:encoder.discard_pending()
            for record in records:
                if 'transaction_index' in record:record['execution']=stream.transactions[record['transaction_index']].summary()
            stream.close()
            self.control_executor.remove_node(self);self.control_executor.shutdown();self.control_executor=None
        if not cancelled:reason='cancellation_unverified'
        save(path/'policy_commands.json',records);save(path/'observations.json',obs_records);save(path/'contacts.json',self.contacts)
        execution=dict(ok=reason is None,reason=reason,failure=failure,chunks=len(records),active_end_sim=self.sim,budget_sim_s=budget,cancel_verified=cancelled,measured_state_fault=self.fault,execution_mode=runtime['mode'],teacher_reference=teacher,
                       inference_p50_s=float(np.median(latencies)) if latencies else None,inference_p95_s=float(np.percentile(latencies,95)) if latencies else None)
        if c3b:execution['c3b_refreshes']=dict(total=retry_budget.total,consecutive=retry_budget.consecutive,reasons=retry_budget.reasons)
        outcome=self.finish(path,meta,execution);self.monitor=False
        if self.fault and execution['reason'] is None:
            execution.update(ok=False,reason=self.fault['reason'],measured_state_fault=self.fault)
            stored=json.loads((path/'metadata.json').read_text());stored['execution']=execution;stored['success']=False;save(path/'metadata.json',stored)
            outcome=score(path,self.plan);save(path/'evaluation/outcome.json',outcome)
        save(path/'contacts.json',self.contacts)
        return dict(scene=scene,visual_mode=mode,path=str(path.relative_to(ROOT)),execution=execution,evaluation=outcome)
