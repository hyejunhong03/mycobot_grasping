"""Unit, timestamp and rejection contracts shared by M0 and later executors.

No ROS/IK/object truth dependencies. Times are simulation seconds, not wall seconds.
This validates sampled target velocities/accelerations, NOT continuous spline dynamics
or collision freedom. M0 uses small, explicitly chosen simulation-only probes.
"""
from dataclasses import dataclass
import numpy as np


class ContractError(ValueError):
    pass


def driving_angle(g, config):
    g = np.asarray(g, dtype=float)
    if not np.isfinite(g).all() or np.any((g < 0) | (g > 1)):
        raise ContractError('gripper_range')
    return config['closed_rad'] + g * (config['open_rad'] - config['closed_rad'])


def gripper_fraction(angle, config):
    return (np.asarray(angle) - config['closed_rad']) / (config['open_rad'] - config['closed_rad'])


def split_actions(actions, config):
    a = np.asarray(actions, dtype=float)
    if a.ndim != 2 or a.shape[1] != 7 or not len(a):
        raise ContractError('action_shape')
    if not np.isfinite(a).all():
        raise ContractError('nonfinite')
    arm, grip = config['arm'], config['gripper']
    if np.any(a[:, :6] < arm['lower']) or np.any(a[:, :6] > arm['upper']):
        raise ContractError('joint_limit')
    drive = driving_angle(a[:, 6], grip)
    return a[:, :6], drive[:, None] * np.asarray(grip['multipliers'])


def validate_motion(actions, times, current, now, config, current_velocity=None):
    """Validate first-point reachability and sampled rate changes, including gripper."""
    arm, fingers = split_actions(actions, config)
    current = np.asarray(current, dtype=float)
    # Measurements may overshoot physical endpoints by numerical sensor/ODE noise.
    # Keep the measured value (no hidden clamp); command limits remain strict.
    if current.shape != (7,) or not np.isfinite(current).all():
        raise ContractError('state_shape')
    tol = config.get('measurement_tolerance', 1e-4)
    if (np.any(current[:6] < np.asarray(config['arm']['lower'])-tol)
            or np.any(current[:6] > np.asarray(config['arm']['upper'])+tol)
            or current[6] < -tol or current[6] > 1+tol):
        raise ContractError('measured_state_range')
    times = np.asarray(times, dtype=float)
    if times.shape != (len(arm),) or not np.isfinite(times).all():
        raise ContractError('time_shape')
    intervals = np.diff(np.r_[now, times])
    if np.any(intervals <= 0):
        raise ContractError('nonincreasing_time')
    physical = np.c_[arm, fingers[:, 0]]
    initial = np.r_[current[:6], config['gripper']['closed_rad'] + current[6] * (config['gripper']['open_rad'] - config['gripper']['closed_rad'])]
    velocity = np.diff(np.vstack([initial, physical]), axis=0) / intervals[:, None]
    limits = np.r_[[config['arm']['probe_velocity_rad_s']] * 6, config['gripper']['probe_velocity_rad_s']]
    if np.any(np.abs(velocity) > limits + 1e-9):
        raise ContractError('velocity_limit')
    v0 = np.zeros(7) if current_velocity is None else np.asarray(current_velocity)
    if v0.shape != (7,) or not np.isfinite(v0).all():
        raise ContractError('velocity_state')
    accel = np.diff(np.vstack([v0, velocity]), axis=0) / intervals[:, None]
    alim = np.r_[[config['arm']['probe_acceleration_rad_s2']] * 6, config['gripper']['probe_acceleration_rad_s2']]
    if np.any(np.abs(accel) > alim + 1e-9):
        raise ContractError('acceleration_limit')
    return arm, fingers


@dataclass
class ChunkGate:
    """Reset invalidates observations and goals even if their timestamps look recent."""
    episode: str
    epoch: int = 0
    last_clock: float = -1.0
    last_image: float = -1.0
    reset_required: bool = False

    def clock(self, now):
        reset = now < self.last_clock - 1e-9
        if reset:
            self.epoch += 1
            self.reset_required = True
            self.last_image = -1.0
        self.last_clock = now
        return reset

    def observation(self, stamp, received_at, now, max_age):
        if self.reset_required:
            raise ContractError("clock_reset_restart_required")
        if not np.isfinite([stamp, received_at, now]).all():
            raise ContractError('nonfinite_time')
        if received_at > now or stamp > now or stamp > received_at:
            raise ContractError('future_image')
        if now - stamp > max_age:
            raise ContractError('stale_image')
        if stamp <= self.last_image:
            raise ContractError('reused_image')
        self.last_image = stamp

    def select(self, actions, t_obs, now, episode, epoch, config):
        if episode != self.episode or epoch != self.epoch:
            raise ContractError('stale_identity')
        if self.reset_required:
            raise ContractError('clock_reset_restart_required')
        a = np.asarray(actions)
        split_actions(a, config)
        timing = config['timing']
        if len(a) != timing['horizon']:
            raise ContractError('horizon')
        if not np.isfinite([t_obs, now]).all() or t_obs > now:
            raise ContractError('invalid_time')
        targets = t_obs + (np.arange(len(a)) + 1) * timing['dt_s']
        keep = np.flatnonzero(targets > now + timing['lead_time_s'])[:timing['execute_steps']]
        # Empty means hold/reobserve. Never rebase an old command onto a new time.
        return a[keep], targets[keep], keep
