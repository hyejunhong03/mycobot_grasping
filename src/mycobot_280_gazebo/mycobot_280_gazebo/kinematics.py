"""Forward and inverse kinematics for the myCobot 280 arm.

The chain below is transcribed from the joint origins in
mycobot_280_m5_adaptive_gripper_gazebo.urdf.xacro. It is checked against the simulator:
running these joint angles through `forward` and comparing with the TF Gazebo publishes
for `gripper_base` agrees to 0.00 mm.

The tool point is passed in rather than baked in, because where the gripper actually
holds something depends on how far it has closed -- see `gripper_gap.gap_at`. Leaving it
fixed grips objects off centre by up to 9 mm across the gripper's size range.
"""

import numpy as np

# Six revolute joints, in the order the controllers expect them.
JOINT_NAMES = [
    "joint2_to_joint1",
    "joint3_to_joint2",
    "joint4_to_joint3",
    "joint5_to_joint4",
    "joint6_to_joint5",
    "joint6output_to_joint6",
]

LIMITS = np.array([
    [-2.9321, 2.9321],
    [-2.4434, 2.4434],
    [-2.6179, 2.6179],
    [-2.6179, 2.6179],
    [-2.7052, 2.7925],
    [-3.14159, 3.14159],
])


def _rpy(roll, pitch, yaw):
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def transform(xyz, roll=0.0, pitch=0.0, yaw=0.0):
    m = np.eye(4)
    m[:3, :3] = _rpy(roll, pitch, yaw)
    m[:3, 3] = xyz
    return m


def _rotate_z(angle):
    m = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    m[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    return m


# (fixed transform applied before the joint, whether a joint rotation follows)
CHAIN = [
    (transform([0, 0, 0.03]), False),                          # world -> g_base
    (transform([0, 0, 0]), False),                             # g_base -> joint1
    (transform([0, 0, 0.13156]), True),                        # joint2_to_joint1
    (transform([0, 0, 0], 0, 1.5708, -1.5708), True),          # joint3_to_joint2
    (transform([-0.1104, 0, 0]), True),                        # joint4_to_joint3
    (transform([-0.096, 0, 0.06462], 0, 0, -1.5708), True),    # joint5_to_joint4
    (transform([0, -0.07318, 0], 1.5708, -1.5708, 0), True),   # joint6_to_joint5
    (transform([0, 0.0456, 0], -1.5708, 0, 0), True),          # joint6output_to_joint6
    (transform([0, 0, 0.034], 1.579, 0, 0), False),            # -> gripper_base
]

# The gripper closes along its own x, and the fingers point along +y.
FINGER_AXIS = np.array([0.0, 1.0, 0.0])
DOWN = np.array([0.0, 0.0, -1.0])


def forward(joints, tool=(0.0, 0.0, 0.0), frames=False):
    """Pose of the tool point given the six joint angles.

    `tool` is in the gripper_base frame. Returns a 4x4 matrix, or with frames=True also
    the joint frames the Jacobian needs.
    """
    m = np.eye(4)
    collected = []
    index = 0
    for fixed, revolute in CHAIN:
        m = m @ fixed
        if revolute:
            collected.append((m.copy(), index))
            m = m @ _rotate_z(joints[index])
            index += 1
    m = m @ transform(tool)
    return (m, collected) if frames else m


def _jacobian(joints, tool):
    end, collected = forward(joints, tool, frames=True)
    tip = end[:3, 3]
    j = np.zeros((6, 6))
    for frame, index in collected:
        axis = frame[:3, :3] @ np.array([0.0, 0.0, 1.0])
        j[:3, index] = np.cross(axis, tip - frame[:3, 3])
        j[3:, index] = axis
    return j


def solve(target, tool=(0.0, 0.0, 0.0), finger_direction=DOWN, seed=None,
          iterations=500, damping=0.08, orientation_weight=0.15):
    """Joint angles putting the tool point at `target` with the fingers pointing along
    `finger_direction`.

    Damped least squares, so it degrades gracefully near singularities instead of
    diverging. Returns (joints, reached position, position error in metres); the caller
    should check the error rather than assume success.
    """
    q = np.array(
        seed if seed is not None else [0.0, -0.5, -0.9, -0.2, 0.0, 0.0], dtype=float
    )
    target = np.asarray(target, dtype=float)
    direction = np.asarray(finger_direction, dtype=float)
    direction = direction / np.linalg.norm(direction)

    for _ in range(iterations):
        pose = forward(q, tool)
        position_error = target - pose[:3, 3]
        fingers = pose[:3, :3] @ FINGER_AXIS
        orientation_error = np.cross(fingers, direction)
        if (np.linalg.norm(position_error) < 1e-4
                and np.linalg.norm(orientation_error) < 1e-3):
            break
        error = np.concatenate(
            [position_error, orientation_error * orientation_weight]
        )
        j = _jacobian(q, tool)
        step = j.T @ np.linalg.solve(
            j @ j.T + damping ** 2 * np.eye(6), error
        )
        q = np.clip(q + step * 0.5, LIMITS[:, 0], LIMITS[:, 1])

    pose = forward(q, tool)
    return q, pose[:3, 3], float(np.linalg.norm(target - pose[:3, 3]))
