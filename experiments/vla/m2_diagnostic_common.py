"""Raw ROS state/velocity and event ordering for D1-D3; never fabricates velocity."""
import json
from pathlib import Path
import sqlite3
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import JointState,CompressedImage
from std_msgs.msg import String


def read(path):return json.loads(Path(path).read_text())


def save(path,data):
    Path(path).write_text(json.dumps(data,indent=2,allow_nan=False,
                           default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x))+'\n')


def raw_state(path,config,with_events=False):
    bag=next((path/'raw').glob('*.db3'));states=[];events=[];last=None;last_image=None
    with sqlite3.connect('file:'+str(bag)+'?mode=ro',uri=True) as db:
        topics={name:i for name,i in db.execute('SELECT name,id FROM topics')}
        jid=topics[config['topics']['joints']];ids=[jid]
        eid=topics.get('/vla/episode_events');rid=topics.get('/vla/hand_camera/image_lossless')
        if with_events:ids.extend(i for i in (eid,rid) if i is not None)
        sql='SELECT id,topic_id,timestamp,data FROM messages WHERE topic_id IN ('+','.join('?' for _ in ids)+') ORDER BY id'
        names=config['arm']['joints']+[config['gripper']['joints'][0]]
        for mid,topic,receipt,blob in db.execute(sql,ids):
            if topic==jid:
                m=deserialize_message(blob,JointState);index={n:i for i,n in enumerate(m.name)}
                if len(m.velocity)!=len(m.name):raise ValueError('Missing actual joint velocities')
                q=np.array([m.position[index[n]] for n in names]);v=np.array([m.velocity[index[n]] for n in names])
                q[6]=(q[6]-config['gripper']['closed_rad'])/(config['gripper']['open_rad']-config['gripper']['closed_rad'])
                stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
                last=dict(bag_id=mid,stamp=stamp,receipt=receipt*1e-9,q=q,velocity=v)
                states.append([stamp,receipt*1e-9,*q,*v,mid])
            elif topic==rid:
                m=deserialize_message(blob,CompressedImage)
                last_image=dict(stamp=m.header.stamp.sec+m.header.stamp.nanosec*1e-9,receipt=receipt*1e-9,bag_id=mid)
            else:
                e=json.loads(deserialize_message(blob,String).data)
                events.append(dict(**e,bag_id=mid,last_joint=last,last_rgb=last_image))
    return np.asarray(states),events


def phase_at(path,time):
    trace=[json.loads(l) for l in (path/'teacher_actions.jsonl').read_text().splitlines()]
    request=[r for r in trace if r['event']=='request' and r['sim_s']<=time]
    meta=read(path/'metadata.json')
    if time>=meta['terminal_hold_start']:return 'terminal_hold'
    return request[-1]['phase'] if request else 'before_teacher'
