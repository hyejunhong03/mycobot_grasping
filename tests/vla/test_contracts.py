import unittest
from pathlib import Path
import numpy as np
import yaml
from vla.contracts import ChunkGate, ContractError, driving_angle, gripper_fraction, split_actions, validate_motion

C = yaml.safe_load((Path(__file__).resolve().parents[2] / 'configs/vla/m0.yaml').read_text())

class Contracts(unittest.TestCase):
    def test_round_trip_and_coupling(self):
        for g in np.linspace(0, 1, 11):
            self.assertAlmostEqual(float(gripper_fraction(driving_angle(g, C['gripper']), C['gripper'])), g)
            _, fingers = split_actions([[0]*6 + [g]], C)
            np.testing.assert_allclose(fingers[0], driving_angle(g, C['gripper']) * np.array([1,1,-1,-1,-1,1]))

    def test_sensor_noise_is_not_command_permission(self):
        current = [0]*6+[1+5e-7]
        validate_motion([[0]*6+[1]], [1.0], current, 0, C)
        with self.assertRaises(ContractError):
            split_actions([current], C)
        with self.assertRaisesRegex(ContractError, 'measured_state_range'):
            validate_motion([[0]*6+[1]], [1.0], [0]*6+[1.01], 0, C)

    def test_reject_bad_output(self):
        for bad in [[np.nan]+[0]*5+[1], [4]+[0]*5+[1], [0]*6+[-.1], [0]*6+[1.1]]:
            with self.assertRaises(ContractError): split_actions([bad], C)

    def test_reachability_uses_time_to_first_point(self):
        a = [[.1]+[0]*5+[1]]
        validate_motion(a, [1.0], [0]*6+[1], 0, C)
        with self.assertRaisesRegex(ContractError, 'velocity'): validate_motion(a, [.01], [0]*6+[1], 0, C)
        with self.assertRaisesRegex(ContractError, 'acceleration'): validate_motion(a, [.2], [0]*6+[1], 0, C)

    def test_causal_image_and_dropout(self):
        gate = ChunkGate('a')
        gate.observation(1, 1.01, 1.02, .1)
        with self.assertRaisesRegex(ContractError, 'reused'): gate.observation(1, 1.01, 1.02, .1)
        with self.assertRaisesRegex(ContractError, 'future'): gate.observation(1.1, 1.1, 1.02, .1)
        with self.assertRaisesRegex(ContractError, 'stale'): gate.observation(1.05, 1.06, 1.3, .1)

    def test_latency_does_not_rebase(self):
        gate = ChunkGate('a'); a = np.tile([0]*6+[1], (16,1))
        # Include a close/lift transition in the dummy chunk, preserved at ORIGINAL times.
        a[4:, 6] = .5; a[6:, 1] = .1
        for delay in [.15, .3]:
            chosen, times, idx = gate.select(a, 10, 10+delay, 'a', 0, C)
            self.assertEqual(len(chosen), 2)
            self.assertTrue((times > 10+delay+.1).all())
            np.testing.assert_allclose(times, 10+(idx+1)*.1)
            np.testing.assert_equal(chosen, a[idx])
        chosen, times, idx = gate.select(a, 10, 12, 'a', 0, C)
        self.assertEqual(len(chosen), 0)
        # Skipping directly into the close transition is not automatically safe.
        chosen, times, _ = gate.select(a, 10, 10.39, 'a', 0, C)
        with self.assertRaises(ContractError): validate_motion(chosen, times, [0]*6+[1], 10.39, C)

    def test_reset_invalidates_same_time_chunk(self):
        gate = ChunkGate('a'); gate.clock(100); self.assertTrue(gate.clock(0))
        a=np.tile([0]*6+[1], (16,1))
        with self.assertRaisesRegex(ContractError,'identity'): gate.select(a, 0, 0, 'a', 0, C)
        with self.assertRaisesRegex(ContractError,'identity'): gate.select(a, 0, 0, 'b', 1, C)
        with self.assertRaisesRegex(ContractError,'restart_required'): gate.select(a, 0, 0, 'a', 1, C)
        fresh = ChunkGate('new_simulator_session')
        self.assertEqual(len(fresh.select(a, 0, 0, 'new_simulator_session', 0, C)[0]), 2)

if __name__ == '__main__': unittest.main()
