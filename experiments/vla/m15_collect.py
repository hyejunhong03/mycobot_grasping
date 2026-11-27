#!/usr/bin/env python3
"""Fixed-camera position probe dataset. Evaluation truth never enters CLIP features."""
import argparse
import itertools
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import rclpy
import yaml
from scipy.spatial.transform import Rotation
from tf2_ros import Buffer,TransformListener
from gazebo_msgs.srv import DeleteEntity,SpawnEntity,SetEntityState
from m0_audit import Audit,seconds
from vla.probe import grid,square224,sha256,validate_splits
from mycobot_280_gazebo.object_sdf import object_sdf,COLOURS
from mycobot_280_gazebo.kinematics import solve,DOWN
from mycobot_280_gazebo.gripper_gap import angle_for_width,pad_vertices,pad_reach_below
from mycobot_280_gazebo.demo_motion import CLEARANCE,GROUND_CLEARANCE


def save(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')


def image(node):
    m=node.latest['rgb']; a=np.frombuffer(m.data,np.uint8).reshape(m.height,m.step)[:,:m.width*3].reshape(m.height,m.width,3).copy()
    if m.encoding=='rgb8': a=cv2.cvtColor(a,cv2.COLOR_RGB2BGR)
    elif m.encoding!='bgr8': raise ValueError(m.encoding)
    return a,seconds(m.header.stamp)


def set_pose(node,name,x,y,z):
    req=SetEntityState.Request();req.state.name=name;req.state.reference_frame='world'
    req.state.pose.position.x=float(x);req.state.pose.position.y=float(y);req.state.pose.position.z=float(z);req.state.pose.orientation.w=1.
    if not node.service(SetEntityState,'/gazebo/set_entity_state',req).success: raise RuntimeError('Failed placement')


def annotate(bgr,background,colour):
    hsv=cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV); _,first,second=COLOURS[colour]
    mask=cv2.inRange(hsv,np.array(first[0]),np.array(first[1]))
    if second: mask |= cv2.inRange(hsv,np.array(second[0]),np.array(second[1]))
    changed=np.max(np.abs(bgr.astype(int)-background.astype(int)),axis=2)>20
    mask[~changed]=0
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask)
    if n<2: raise ValueError('No target mask')
    index=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]); x,y,w,h,area=map(int,stats[index])
    if area<64 or min(x,y)<8 or x+w>632 or y+h>472: raise ValueError('Target invisible/clipped')
    if sum(stats[1:,cv2.CC_STAT_AREA])-area>max(20,.1*area): raise ValueError('Ambiguous target mask')
    return ((labels==index)*255).astype(np.uint8),[x,y,x+w-1,y+h-1],[x+(w-1)/2,y+(h-1)/2],w


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    cfg=yaml.safe_load((ROOT/'configs/vla/m1_5.yaml').read_text()); c=cfg['collection']
    camera=yaml.safe_load((ROOT/'configs/vla/camera.yaml').read_text()); positions=grid(cfg)
    save(out/'protocol.json',cfg);save(out/'positions_and_splits.json',positions)
    # Validate all planned pick/lift poses before rendering or model evaluation.
    ik=[];pads=pad_vertices()
    for p in positions:
        for size in c['sizes_m']:
            closed,_,tool=angle_for_width(pads,size,clearance=CLEARANCE)
            height=max(size/2,pad_reach_below(pads,closed)+GROUND_CLEARANCE); seed=None;errors=[]
            for z in (.09,height,.14):
                q,_,err=solve([*p['xy'],z],tool=tool,seed=seed,finger_direction=DOWN);seed=q;errors.append(err)
            if max(errors)>.002: raise ValueError(f'Unreachable planned position {p["position_id"]}, size={size}: {errors}')
            ik.append(dict(position=p['position_id'],size=size,errors_m=errors))
    save(out/'ik_precheck.json',ik)
    for d in ('rgb','input224','masks','source_snapshot'): (out/d).mkdir()
    files=['configs/vla/m1_5.yaml','configs/vla/camera.yaml','experiments/vla/m15_collect.py','vla/probe.py']
    for name in files:
        dst=out/'source_snapshot'/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((ROOT/name).read_bytes())
    node=Audit(yaml.safe_load((ROOT/'configs/vla/m0.yaml').read_text()),out)
    buffer=Buffer();listener=TransformListener(buffer,node)
    rows=[]
    try:
        node.wait(lambda:all(k in node.latest for k in ('rgb','joints','urdf','models','camera_info')),30)
        if 'mycobot_280' not in node.latest['models'].name: raise RuntimeError('Expected simulator robot missing')
        for module in ('go_home','go_look'):
            if node.child(module,[],module)['exit']: raise RuntimeError('Observation pose failed')
        req=DeleteEntity.Request();req.name='cube'
        if not node.service(DeleteEntity,'/delete_entity',req).success: raise RuntimeError('Original cube removal failed')
        node.spin(1);q0=node.current()
        origin=ET.fromstring(node.latest['urdf']).find("joint[@name='camera_mount_joint']/origin")
        for field,key in [('xyz','camera_xyz'),('rpy','camera_rpy')]:
            if not np.allclose(list(map(float,origin.get(field).split())),list(map(float,camera[key].split())),atol=1e-9,rtol=0): raise RuntimeError('Camera differs')
        node.wait(lambda:buffer.can_transform('camera_link_optical','world',rclpy.time.Time()),10)
        tf=buffer.lookup_transform('camera_link_optical','world',rclpy.time.Time()).transform
        rotation=Rotation.from_quat([tf.rotation.x,tf.rotation.y,tf.rotation.z,tf.rotation.w]).as_matrix()
        translation=np.array([tf.translation.x,tf.translation.y,tf.translation.z]);k=np.array(node.latest['camera_info'].k).reshape(3,3)
        background,_=image(node);cv2.imwrite(str(out/'background.png'),background)
        save(out/'camera.json',dict(camera=camera,world_to_optical_rotation=rotation.tolist(),world_to_optical_translation=translation.tolist(),K=k.tolist(),qg=q0.tolist()))
        variants=list(itertools.product(c['colours'],c['sizes_m']))
        for vi,(colour,size) in enumerate(variants):
            name=f'm15_{colour}_{round(size*1000)}';sdf=ET.fromstring(object_sdf(size,colour=colour,name=name))
            ET.SubElement(sdf.find('model'),'static').text='true'
            req=SpawnEntity.Request();req.name=name;req.xml=ET.tostring(sdf,encoding='unicode');req.reference_frame='world';req.initial_pose.position.x=3.+vi;req.initial_pose.position.z=size/2;req.initial_pose.orientation.w=1.
            if not node.service(SpawnEntity,'/spawn_entity',req).success: raise RuntimeError('Probe cube spawn failed')
        # One visible object at a time; variants outside view are static, with no reset-clock calls.
        for vi,(colour,size) in enumerate(variants):
            name=f'm15_{colour}_{round(size*1000)}'
            for p in positions:
                x,y=p['xy'];set_pose(node,name,x,y,size/2);settled=node.sim+c['settle_sim_s']
                node.wait(lambda:seconds(node.latest['rgb'].header.stamp)>settled,10)
                a,stamp=image(node);mask,bbox,uv,width=annotate(a,background,colour)
                node.wait(lambda:seconds(node.latest['rgb'].header.stamp)>stamp+.05,10)
                b,stamp2=image(node);mask2,bbox2,uv2,width2=annotate(b,background,colour)
                if np.max(np.abs(np.array(bbox)-bbox2))>1: raise RuntimeError('Unstable/stale image bbox')
                drift=float(np.max(np.abs(node.current()-q0)))
                if drift>.001: raise RuntimeError('Observation pose drift')
                corners=np.array([[x+dx*size/2,y+dy*size/2,z*size] for dx,dy,z in itertools.product((-1,1),(-1,1),(0,1))])
                cam=corners@rotation.T+translation;proj=cam@k.T;proj=proj[:,:2]/proj[:,2:3]
                box_geometry=np.r_[proj.min(axis=0),proj.max(axis=0)]
                bbox_delta=float(np.max(np.abs(box_geometry-bbox2)))
                if bbox_delta>c['max_projected_bbox_error_px']: raise RuntimeError(f'GT mask/projection disagree {p["position_id"]}: {bbox_delta:.2f} px')
                sid=f'{p["position_id"]}_{colour}_{round(size*1000)}'
                for directory,data in [('rgb',b),('input224',square224(b)),('masks',mask2)]:
                    if not cv2.imwrite(str(out/directory/(sid+'.png')),data): raise RuntimeError('PNG write failed')
                row=dict(p,sample_id=sid,colour=colour,size_m=size,uv=uv2,object_width_px=width2,bbox=bbox2,
                         projected_bbox=box_geometry.tolist(),bbox_projection_delta_px=bbox_delta,
                         image_stamp=stamp2,received_sim=node.sim,pose_drift_rad=drift,
                         rgb=f'rgb/{sid}.png',input224=f'input224/{sid}.png',mask=f'masks/{sid}.png')
                for key in ('rgb','input224','mask'): row[key+'_sha256']=sha256(out/row[key])
                rows.append(row)
                with (out/'samples.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                if len(rows)%20==0:print(f'COLLECT {len(rows)}/{len(positions)*len(variants)}',flush=True)
            set_pose(node,name,3.+vi,0,size/2);node.spin(.2)
        validate_splits(rows)
        save(out/'collection.json',dict(completed=True,positions=len(positions),samples=len(rows),
             split_counts={s:sum(r['split']==s for r in rows) for s in ('train','validation','test')},
             source_hashes={name:sha256(ROOT/name) for name in files},leakage_count=0,
             static_objects=True,gt_method='colour+background-difference mask, checked against projected 3D box corners',
             max_bbox_projection_delta_px=max(r['bbox_projection_delta_px'] for r in rows)))
        print('COLLECTION COMPLETE',flush=True)
    except BaseException as exc:
        save(out/'collection_error.json',dict(error=repr(exc),completed_samples=len(rows)))
        raise
    finally:
        node.destroy_node()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    rclpy.init(args=[])
    try:run(args.output.resolve())
    finally:
        if rclpy.ok():rclpy.shutdown()
