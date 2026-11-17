import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).resolve().parents[2]/'experiments/vla/verify_m1.py'
try:
    spec = importlib.util.spec_from_file_location('verify_m1', SCRIPT)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    ROS = True
except ImportError:
    ROS = False


@unittest.skipUnless(ROS, 'source ROS environment for recorded-message verifier')
class M1Verification(unittest.TestCase):
    def test_corruption_is_detected_without_replacing_baseline(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'episode'
            (path/'raw').mkdir(parents=True)
            (path/'rgb').mkdir()
            names = {'steps_sha256':'steps.npz', 'signals_sha256':'signals.npz',
                     'metadata_sha256':'metadata.json', 'raw_bag_sha256':'raw/raw_0.db3'}
            row = dict(path='episode', frames='1')
            for key, filename in names.items():
                (path/filename).write_bytes(filename.encode())
                row[key] = verifier.digest(path/filename)
            image = path/'rgb/000000.png'
            image.write_bytes(b'original pixels')
            row['rgb_sequence_sha256'] = hashlib.sha256(bytes.fromhex(verifier.digest(image))).hexdigest()
            self.assertTrue(verifier.hash_check(root, row)['passed'])
            baseline = dict(row)
            (path/'steps.npz').write_bytes(b'changed after collection')
            with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
                verifier.hash_check(root, row)
            self.assertEqual(row, baseline)

    def test_repeats_are_not_five_geometrically_distinct_paths(self):
        paths = {f'S0_{i}': np.array([0., .1, .2])+i*1e-6 for i in range(5)}
        paths['S1'] = np.array([.1, .1, .2])
        paths['S2'] = np.array([.2, .1, .2])
        self.assertEqual(len(verifier.cluster_paths(paths)), 3)
        paths['S3'] = np.array([.3, .1, .2])
        paths['S4'] = np.array([.4, .1, .2])
        self.assertEqual(len(verifier.cluster_paths(paths)), 5)

    def test_independent_interpolation_and_clock_reversal(self):
        result, valid = verifier.interpolate([0., .1, .2], np.array([[1.], [1.2], [1.4]]),
                                             np.array([.05, .15, .3]), .11)
        np.testing.assert_allclose(result[:2,0], [1.1, 1.3])
        np.testing.assert_array_equal(valid, [True, True, False])
        with self.assertRaisesRegex(ValueError, 'nonmonotonic'):
            verifier.interpolate([0., .1, .05], np.zeros((3,1)), np.array([.02]), .1)


if __name__ == '__main__':
    unittest.main()
