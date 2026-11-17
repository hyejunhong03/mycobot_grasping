import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from vla.data.dataset import EpisodeSamples


class DatasetBoundary(unittest.TestCase):
    def test_rgb_and_ground_truth_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)
            (path/'rgb').mkdir()
            image=np.zeros((480,640,3),dtype=np.uint8)
            image[:,:,2]=255
            cv2.imwrite(str(path/'rgb/000000.png'),image)
            (path/'metadata.json').write_text(json.dumps(dict(success=True,mode='teacher',language='pick the red cube',target_id='secret',object_xyz=[1,2,3])))
            np.savez(path/'steps.npz',frame_index=[0],qg_actual=np.zeros((1,7)),action=np.zeros((1,16,7)),
                     action_mask=np.ones((1,16),dtype=bool),source_goal_ids=['secret'])
            sample=EpisodeSamples(path)[0]
            self.assertEqual(set(sample),{'rgb','language','qg_actual','action','action_mask'})
            self.assertEqual(sample['rgb'].shape,(3,224,224))
            np.testing.assert_array_equal(sample['rgb'][:,112,112],[255,0,0])
            np.testing.assert_array_equal(sample['rgb'][:,0,0],[0,0,0])

if __name__=='__main__':
    unittest.main()
