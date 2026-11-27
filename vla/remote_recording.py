"""Independent ROS acquisition process; policy/control never waits on raw callbacks.

Event payload times are assigned by the control process and preserved over IPC.
Bag ID order is recorder arrival order, not exact control-callback order. Command
logs therefore explicitly carry the measured state, velocity and header timestamp.
"""
import json,multiprocessing as mp,time


def _record(connection,path,config):
    import rclpy
    from rclpy.node import Node
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile,ReliabilityPolicy
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import Image,JointState,CameraInfo
    from control_msgs.msg import JointTrajectoryControllerState
    from std_msgs.msg import String
    from vla.data.recording import EpisodeRecorder
    rclpy.init(args=[]);node=Node('vla_raw_recorder');executor=SingleThreadedExecutor();executor.add_node(node);recorder=None
    try:
        recorder=EpisodeRecorder(path,config);clock=[None];qos=QoSProfile(depth=2000,reliability=ReliabilityPolicy.BEST_EFFORT)
        def on_clock(m):
            clock[0]=m.clock.sec+m.clock.nanosec*1e-9;recorder.consume('clock',m,clock[0])
        node.create_subscription(Clock,'/clock',on_clock,qos)
        for key,typ,topic in [('joints',JointState,config['topics']['joints']),('rgb',Image,config['topics']['rgb']),('camera_info',CameraInfo,config['topics']['camera_info']),('arm',JointTrajectoryControllerState,config['arm']['state']),('gripper',JointTrajectoryControllerState,config['gripper']['state'])]:
            def receive(m,k=key):
                if clock[0] is not None:recorder.consume(k,m,clock[0])
            node.create_subscription(typ,topic,receive,qos)
        deadline=time.monotonic()+15
        while clock[0] is None:
            if time.monotonic()>deadline:raise RuntimeError('Recorder clock unavailable')
            executor.spin_once(timeout_sec=.01)
        connection.send(dict(ready=True))
        while rclpy.ok():
            while connection.poll():
                command=connection.recv()
                if command['command']=='close':
                    summary=recorder.close();recorder=None;connection.send(dict(closed=True,summary=summary));return
                row=command['event'];recorder.events.append(row)
                recorder._enqueue('event',String(data=json.dumps(row)),row['sim_s'],row['wall_monotonic_s'])
            executor.spin_once(timeout_sec=.001)
            if recorder.error:raise RuntimeError('Recorder writer failed') from recorder.error
    except BaseException as exc:
        try:connection.send(dict(error=repr(exc)))
        except (EOFError,OSError):pass
    finally:
        if recorder:
            try:recorder.close()
            except Exception:pass
        executor.remove_node(node);executor.shutdown();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        connection.close()


class RemoteRecorder:
    def __init__(self,path,config):
        ctx=mp.get_context('spawn');self.connection,child=ctx.Pipe();self.events=[];self.closed=False;self.last_health_check=0.
        self.process=ctx.Process(target=_record,args=(child,str(path),config),daemon=True);self.process.start();child.close()
        if not self.connection.poll(30):self.process.terminate();self.process.join(3);raise RuntimeError('Recorder startup timeout')
        reply=self.connection.recv()
        if not reply.get('ready'):self.process.join(3);raise RuntimeError('Recorder startup: '+str(reply))
    def consume(self,*args):
        # Real acquisition is in the child. Check that no recorder failure is hidden.
        now=time.monotonic()
        if now-self.last_health_check<.1:return
        self.last_health_check=now
        if not self.process.is_alive():raise RuntimeError('Recorder process stopped')
        if self.connection.poll():raise RuntimeError('Recorder error: '+str(self.connection.recv()))
    def event(self,name,sim_s,**fields):
        row=dict(event=name,sim_s=float(sim_s),wall_monotonic_s=time.monotonic(),**fields);self.events.append(row);self.connection.send(dict(command='event',event=row))
    def close(self):
        if self.closed:raise RuntimeError('Recorder already closed')
        try:
            self.connection.send(dict(command='close'))
            if not self.connection.poll(40):raise RuntimeError('Recorder close timeout')
            reply=self.connection.recv()
            if not reply.get('closed'):raise RuntimeError('Recorder close: '+str(reply))
            return reply['summary']
        finally:
            self.process.join(3)
            if self.process.is_alive():self.process.terminate();self.process.join(3)
            self.connection.close();self.closed=True
