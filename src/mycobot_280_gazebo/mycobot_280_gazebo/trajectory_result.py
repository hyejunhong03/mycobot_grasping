"""Bounded action completion checks shared by simulation motion helpers."""
import json
import os
import time
import rclpy
from action_msgs.msg import GoalStatus
from rosidl_runtime_py.convert import message_to_ordereddict


def send_and_wait(node, client, goal, label, timeout=30.0):
    def trace(event, **fields):
        path = os.environ.get('MYCOBOT_ACTION_TRACE')
        if path:
            record = dict(event=event, label=label,
                          phase=getattr(node, 'trace_phase', None),
                          sim_s=node.get_clock().now().nanoseconds * 1e-9,
                          wall_monotonic_s=time.monotonic(), **fields)
            with open(path, 'a', encoding='utf-8') as stream:
                stream.write(json.dumps(record) + '\n')

    if os.environ.get('MYCOBOT_ACTION_TRACE'):
        if node.get_parameter('use_sim_time').value:
            deadline = time.monotonic() + 3.0
            while node.get_clock().now().nanoseconds == 0 and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.01)
            if node.get_clock().now().nanoseconds == 0:
                node.get_logger().error(f'{label}: simulation clock unavailable')
                return False
        trace('request', goal=message_to_ordereddict(goal))
    send = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, send, timeout_sec=timeout)
    if not send.done():
        # A goal may still be accepted after our wait expired. Cancel it if delivered.
        def cancel_late(future):
            if not future.exception():
                handle = future.result()
                if handle and handle.accepted:
                    handle.cancel_goal_async()
        send.add_done_callback(cancel_late)
        node.get_logger().error(f'{label}: acceptance timeout')
        return False
    if send.exception():
        node.get_logger().error(f'{label}: {send.exception()}')
        return False
    handle = send.result()
    if handle is None or not handle.accepted:
        node.get_logger().error(f'{label}: goal rejected')
        return False
    if os.environ.get('MYCOBOT_ACTION_TRACE'):
        trace('accepted', goal_id=[int(x) for x in handle.goal_id.uuid])
    future = handle.get_result_async()
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done():
        cancel = handle.cancel_goal_async()
        rclpy.spin_until_future_complete(node, cancel, timeout_sec=3.0)
        node.get_logger().error(f'{label}: execution timeout; cancellation requested')
        return False
    if future.exception():
        node.get_logger().error(f'{label}: {future.exception()}')
        return False
    result = future.result()
    trace('result', status=result.status, error_code=result.result.error_code,
          error_string=result.result.error_string)
    ok = result.status == GoalStatus.STATUS_SUCCEEDED and result.result.error_code == 0
    if not ok:
        node.get_logger().error(f'{label}: status={result.status}, error_code='
                                f'{result.result.error_code}: {result.result.error_string}')
    return ok
