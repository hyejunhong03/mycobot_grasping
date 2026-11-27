import importlib.util
from pathlib import Path
import tempfile
import unittest
import torch
from vla.models.act import ACT,loss
from vla.checkpoint import load,contract_id

spec=importlib.util.spec_from_file_location('e_common',Path(__file__).resolve().parents[2]/'experiments/vla/e_common.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)

class ESeries(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.cfg=dict(d_model=32,heads=4,feedforward=64,context_layers=1,decoder_layers=1,posterior_layers=1,latent_dim=8,horizon=4,dropout=0.)
        self.v=torch.randn(2,49,768);self.t=torch.randn(2,512);self.s=torch.randn(2,7)
    def test_auxiliary_shares_action_visual_path_and_does_not_change_initial_policy(self):
        torch.manual_seed(42);base=ACT(self.cfg,'patch').eval()
        torch.manual_seed(42);aux=ACT(dict(self.cfg,visual_xy_aux=True),'patch').eval()
        self.assertTrue(torch.equal(base.predict(self.v,self.t,self.s),aux.predict(self.v,self.t,self.s)))
        aux.train();out=aux(self.v,self.t,self.s);out['visual_xy'].square().mean().backward()
        self.assertGreater(aux.visual_proj.weight.grad.abs().sum().item(),0.)
        self.assertIsNone(aux.action_head.weight.grad)
        # Drop the auxiliary head for inference: action predictions must stay identical.
        base.load_state_dict({k:v for k,v in aux.state_dict().items() if not k.startswith('visual_xy_head.')})
        aux.eval();self.assertTrue(torch.equal(base.predict(self.v,self.t,self.s),aux.predict(self.v,self.t,self.s)))
    def test_token_mask_training_only_and_all_state_information_removed_from_context(self):
        m=ACT(self.cfg,'patch').train();mask=torch.ones(2,dtype=torch.bool)
        a=m(self.v,self.t,self.s,state_token_mask=mask)['action']
        b=m(self.v,self.t,self.s+5,state_token_mask=mask)['action']
        self.assertTrue(torch.equal(a,b))
        m.eval()
        with self.assertRaises(ValueError):m(self.v,self.t,self.s,state_token_mask=mask)
    def test_augmentation_does_not_corrupt_gripper_or_global_rng(self):
        s=torch.zeros(1024,7);g=torch.Generator().manual_seed(8);before=torch.get_rng_state().clone()
        a,mask=e.augment(s,dict(state_noise_std=.1,q5_noise_std=.2,state_dropout=.3),g)
        self.assertTrue(torch.equal(a[:,6],s[:,6]));self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertGreater(a[:,4].std().item(),a[:,0].std().item()*1.5)
        self.assertGreater(mask.float().mean().item(),.2);self.assertLess(mask.float().mean().item(),.4)
    def test_truth_alignment_does_not_use_future_or_stale_position(self):
        xy,valid=e.aligned_xy([[1,.1,.2],[2,.3,.4]],[.9,1.05,1.5,2.01],.1)
        self.assertEqual(valid.tolist(),[False,True,False,True]);self.assertEqual(xy[1].tolist(),[.1,.2])
    def test_aux_checkpoint_compatible_with_runtime_loader(self):
        m=ACT(dict(self.cfg,visual_xy_aux=True),'patch').eval();contract={'test':True}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.pt';torch.save(dict(state_dict=m.state_dict(),model_config=m.config,visual_mode='patch',contract=contract,contract_sha256=contract_id(contract)),p)
            loaded,_=load(p);self.assertTrue(torch.equal(m.predict(self.v,self.t,self.s),loaded.predict(self.v,self.t,self.s)))
    def test_lr_preserves_c0_prefix_then_holds_floor(self):
        tc=dict(learning_rate=1e-4,min_learning_rate=1e-5)
        self.assertAlmostEqual(e.learning_rate(1,tc),1e-4)
        self.assertEqual(e.learning_rate(3001,tc),1e-5);self.assertEqual(e.learning_rate(24000,tc),1e-5)
