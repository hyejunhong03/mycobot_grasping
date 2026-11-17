"""ROS message/action unit tests; source /opt/ros/humble/setup.bash first.

No nodes, middleware sockets, simulator or robot are created by these tests.
"""
import sys
import json
import tempfile
import numpy as np
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/mycobot_280_gazebo'))
try:
    from vla.ros_executor import goal
    from mycobot_280_gazebo.trajectory_result import send_and_wait
    ROS=True
except ImportError:
    ROS=False


@unittest.skipUnless(ROS, 'source ROS Humble environment to run message tests')
class RosContracts(unittest.TestCase):
    def test_anchor_and_absolute_time(self):
        g=goal(['j'],[[.1],[.2]],[10.4,10.5],10.3,initial=[0])
        self.assertEqual(g.trajectory.header.stamp.sec,10)
        self.assertEqual(g.trajectory.header.stamp.nanosec,300000000)
        pts=g.trajectory.points
        self.assertEqual([p.time_from_start.nanosec for p in pts],[0,100000000,200000000])
        self.assertEqual(list(pts[0].positions),[0])
        self.assertEqual(list(pts[1].velocities),[])  # not forced zero at each point

    def test_nonincreasing_time(self):
        with self.assertRaises(ValueError):goal(['j'],[[0],[0]],[11,11],10)

    def test_controller_failure_not_success(self):
        for status,code,want in [(4,0,True),(4,-4,False),(5,0,False),(6,-5,False)]:
            terminal=Mock();terminal.done.return_value=True;terminal.exception.return_value=None
            terminal.result.return_value=NS(status=status,result=NS(error_code=code,error_string='test'))
            handle=Mock(accepted=True);handle.get_result_async.return_value=terminal
            accepted=Mock();accepted.done.return_value=True;accepted.exception.return_value=None;accepted.result.return_value=handle
            client=Mock();client.send_goal_async.return_value=accepted
            with patch('mycobot_280_gazebo.trajectory_result.rclpy.spin_until_future_complete'):
                self.assertEqual(send_and_wait(Mock(),client,object(),'test'),want)

    def test_timeout_requests_cancel(self):
        terminal=Mock();terminal.done.return_value=False
        handle=Mock(accepted=True);handle.get_result_async.return_value=terminal
        accepted=Mock();accepted.done.return_value=True;accepted.exception.return_value=None;accepted.result.return_value=handle
        client=Mock();client.send_goal_async.return_value=accepted
        with patch('mycobot_280_gazebo.trajectory_result.rclpy.spin_until_future_complete'):
            self.assertFalse(send_and_wait(Mock(),client,object(),'test'))
        handle.cancel_goal_async.assert_called_once()

    def test_teacher_event_trace(self):
        terminal=Mock();terminal.done.return_value=True;terminal.exception.return_value=None
        terminal.result.return_value=NS(status=4,result=NS(error_code=0,error_string='ok'))
        handle=Mock(accepted=True);handle.goal_id=NS(uuid=np.ones(16,dtype=np.uint8));handle.get_result_async.return_value=terminal
        accepted=Mock();accepted.done.return_value=True;accepted.exception.return_value=None;accepted.result.return_value=handle
        client=Mock();client.send_goal_async.return_value=accepted
        node=Mock();node.trace_phase='approach';node.get_clock().now.return_value.nanoseconds=12_000_000_000
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'actions.jsonl'
            with patch.dict('os.environ',{'MYCOBOT_ACTION_TRACE':str(path)}), patch('mycobot_280_gazebo.trajectory_result.rclpy.spin_until_future_complete'):
                self.assertTrue(send_and_wait(node,client,goal(['j'],[[.1]],[13.],12.),'arm'))
            records=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r['event'] for r in records],['request','accepted','result'])
            self.assertEqual(records[0]['goal']['trajectory']['joint_names'],['j'])
            self.assertEqual(records[1]['goal_id'],[1]*16)
            self.assertEqual(records[-1]['sim_s'],12.)

if __name__=='__main__':unittest.main()
