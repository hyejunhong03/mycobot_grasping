import pickle,unittest
from types import SimpleNamespace as NS
import numpy as np
from vla.inference_worker import live_rgb_view,save_input_rgb,Request

def test_saved_policy_rgb_is_pixel_exact(tmp_path):
    import cv2,hashlib
    rgb=np.random.default_rng(7).integers(0,256,(3,224,224),dtype=np.uint8)
    path=tmp_path/'input.png';digest=save_input_rgb(rgb,path)
    loaded=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB).transpose(2,0,1)
    np.testing.assert_array_equal(loaded,rgb)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest

class WorkerProtocol(unittest.TestCase):
    def test_pipe_image_restores_live_layout_and_exact_pixels(self):
        original=np.arange(224*224*3,dtype=np.uint8).reshape(224,224,3).transpose(2,0,1)
        serialized=pickle.loads(pickle.dumps(original));restored=live_rgb_view(serialized)
        self.assertEqual(restored.strides,original.strides)
        np.testing.assert_array_equal(restored,original)
    def test_dead_worker_becomes_reported_failure(self):
        class Connection:
            def poll(self):return True
            def recv(self):raise EOFError()
        worker=NS(connection=Connection(),pending=None);request=Request(worker,0);worker.pending=request
        self.assertTrue(request.done())
        with self.assertRaisesRegex(RuntimeError,'worker transport closed'):request.result()
    def test_wrong_request_id_never_returns_action(self):
        worker=NS(pending=None);request=Request(worker,2);request.reply=dict(id=1,prediction='wrong')
        with self.assertRaisesRegex(RuntimeError,'identity mismatch'):request.result()
if __name__=='__main__':unittest.main()
