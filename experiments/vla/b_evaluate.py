#!/usr/bin/env python3
"""Same guarded K=2 complete-chunk execution across B-series and state scalers."""
import argparse,copy,json,subprocess,sys,time
from pathlib import Path
import numpy as np,rclpy,torch,yaml
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from m2_runtime import LearnedCollector
from m2_d5_analyze import save,sha
from m2_d10_live import observe
from vla.checkpoint import load,assert_camera_mount
from vla.inference_worker import PolicyWorker
BASE=ROOT/'experiments/vla/artifacts/b_series_20261118';A=ROOT/'experiments/vla/artifacts'

class EvaluationCollector(LearnedCollector):
    perturbation=0.
    def prepare(self,path,scene,mode):
        meta=super().prepare(path,scene,mode)
        if self.perturbation:
            target=self.current().copy();target[4]+=self.perturbation;target[6]=np.clip(target[6],0,1)
            result=self.move(target,duration=.8,start_delay=.05)
            if not result['ok']:raise RuntimeError('Held-out setup failed')
            self.spin(.1);stamp,q,bgr,receipt=observe(self,self.sim)
            meta.update(ready_sim=receipt,episode_start_sim=stamp,initial_qg=q.tolist(),held_out_perturbation=dict(joint=5,delta_rad=self.perturbation,setup=result))
            self.event('held_out_observation_ready',joint=5,delta_rad=self.perturbation)
        return meta

def run(names,replicas,video,*,output_root=None,checkpoints=None):
    root=BASE/'evaluation' if output_root is None else Path(output_root);root.mkdir(exist_ok=True,parents=True)
    cfg=yaml.safe_load((ROOT/'configs/vla/m2.yaml').read_text());cfg['execution']=yaml.safe_load((ROOT/'configs/vla/m2_execution.yaml').read_text());cfg['execution']['mode']='complete_chunk'
    robot=yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text());plan=yaml.safe_load((ROOT/'configs/vla/m1.yaml').read_text());checkpoint_robot=copy.deepcopy(robot)
    for k in ['arm','gripper']:
        robot[k]['probe_velocity_rad_s']=cfg['rollout'][k+'_velocity_rad_s'];robot[k]['probe_acceleration_rad_s2']=cfg['rollout'][k+'_acceleration_rad_s2']
    reference=json.loads((A/'m1_z20/episodes/S0_00/metadata.json').read_text())
    torch.set_num_threads(2)
    for name in names:
        cfg.pop('_initial_reference_qg',None)
        cfg['_experiment_purpose']=name+': matched data/normalization intervention with unchanged guarded executor'
        checkpoint=checkpoints[name] if checkpoints is not None else (A/'m2_patch_matched/best.pt' if name=='B0' else BASE/'models'/name/'best.pt')
        policy,ck=load(checkpoint);ck['_path']=str(checkpoint)
        expected=copy.deepcopy(ck['contract']);expected.update(camera=yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text()),clip=cfg['clip'],joint_names=robot['arm']['joints'],joint_lower=robot['arm']['lower'],joint_upper=robot['arm']['upper'],gripper=checkpoint_robot['gripper'],timing=robot['timing'])
        assert expected==ck['contract']
        out=root/name;out.mkdir(exist_ok=True);node=EvaluationCollector(robot,plan,out);worker=None;progress=[]
        save(out/'protocol.json',dict(config=cfg,execution_contract=robot,checkpoint_contract=ck['contract'],checkpoint_sha256=sha(checkpoint),replicas=replicas,held_out_q5_rad=.005))
        try:
            node.wait(lambda:node.sim>0 and all(k in node.latest for k in ['joints','arm','gripper','rgb','models','urdf']),30)
            assert_camera_mount(node.latest['urdf'],ck['contract']['camera'])
            (out/'robot.urdf').write_text(node.latest['urdf'])
            worker=PolicyWorker(checkpoint,cfg['clip'],plan['instruction'])
            for condition,index in [('normal',i) for i in range(replicas)]+[('q5_plus005',0)]:
                path=out/f'{condition}_{index:02d}'
                if (path/'result.json').exists():progress.append(json.loads((path/'result.json').read_text()));continue
                if path.exists():raise RuntimeError('Incomplete evaluation '+str(path))
                node.perturbation=.005 if condition=='q5_plus005' else 0.
                cfg['_initial_reference_qg']=list(reference['initial_qg']);cfg['_initial_reference_qg'][4]+=node.perturbation
                recorder=None;log=None;obs=out/f'observer_{condition}_{index:02d}'
                try:
                    if video and index==0 and condition=='normal':
                        log=(out/'observer.log').open('w');recorder=subprocess.Popen([sys.executable,'experiments/vla/record_observer.py','--output',str(obs),'--duration-wall','180'],stdout=log,stderr=subprocess.STDOUT)
                        deadline=time.monotonic()+15
                        while not (obs/'ready.json').exists():
                            if recorder.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Observer failed')
                            node.spin(.05)
                    row=node.learned(path,'S0',policy,worker,ck,cfg);row.update(condition=condition,replica=index,model=name);save(path/'result.json',row)
                finally:
                    if recorder:
                        node.spin(.1)  # Ensure camera coverage extends past episode end.
                        (obs/'stop').touch()
                        try:recorder.wait(timeout=30)
                        except subprocess.TimeoutExpired:recorder.terminate();recorder.wait(timeout=5)
                        log.close()
                if recorder:
                    subprocess.run([sys.executable,'experiments/vla/export_observer_video.py','--recording',str(obs),'--episode',str(path),'--output',str(out/f'{name}_S0.webm')],check=True)
                progress.append(row);save(out/'progress.json',progress)
                print(f'EVAL {name} {condition}/{index} success={row["evaluation"]["success"]} reason={row["execution"]["reason"]}',flush=True)
            worker.close();assert worker.before==worker.after
            save(out/'integrity.json',dict(clip_before=worker.before,clip_after=worker.after,checkpoint_sha256=sha(checkpoint),completed=True))
        finally:
            if worker and not worker.closed:worker.close()
            if node.recorder:node.recorder.close();node.recorder=None
            node.destroy_node()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+');p.add_argument('--replicas',type=int,default=3);p.add_argument('--video',action='store_true');a=p.parse_args();rclpy.init(args=[])
    try:run(a.names,a.replicas,a.video)
    finally:rclpy.shutdown()
