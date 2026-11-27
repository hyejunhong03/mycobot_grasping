import copy
from pathlib import Path
import tempfile
import unittest
import torch
from vla.models.act import ACT,loss
from vla.checkpoint import load,contract_id,assert_camera_mount


class ACTContracts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(7)
        self.cfg=dict(d_model=32,heads=4,feedforward=64,context_layers=1,decoder_layers=1,posterior_layers=1,latent_dim=8,horizon=4,dropout=0.)
        self.state=torch.randn(2,7);self.text=torch.randn(2,512)
        self.target=torch.randn(2,4,7);self.mask=torch.tensor([[1,1,0,0],[1,1,1,0]],dtype=torch.bool)

    def test_both_visual_paths_shape_tokens_and_gradients(self):
        for mode,n in [('global',4),('patch',52)]:
            model=ACT(self.cfg,mode)
            visual=torch.randn(2,512) if mode=='global' else torch.randn(2,49,768)
            out=model(visual,self.text,self.state,actions=self.target,action_mask=self.mask)
            self.assertEqual(out['action'].shape,(2,4,7));self.assertEqual(out['context_tokens'],n)
            self.assertTrue(((out['action'][...,6]>0)&(out['action'][...,6]<1)).all())
            values=loss(out,self.target,self.mask);values['total'].backward()
            for part in (model.visual_proj,model.text_proj,model.state_proj,model.decoder,model.posterior):
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in part.parameters()))

    def test_padding_does_not_change_posterior_or_loss(self):
        model=ACT(self.cfg,'global');changed=self.target.clone();changed[~self.mask]=float('nan')
        a=model.encode_posterior(self.state,self.target,self.mask);b=model.encode_posterior(self.state,changed,self.mask)
        for x,y in zip(a,b):torch.testing.assert_close(x,y)
        pred=torch.randn_like(self.target,requires_grad=True)
        out=dict(action=pred,mu=None,logvar=None)
        x=loss(out,self.target,self.mask)['total'];y=loss(out,changed,self.mask)['total'];torch.testing.assert_close(x,y)
        y.backward();self.assertTrue((pred.grad[~self.mask]==0).all())
        with self.assertRaises(ValueError):model.encode_posterior(self.state,self.target,torch.zeros_like(self.mask))

    def test_eval_is_zero_latent_and_rejects_gt(self):
        model=ACT(self.cfg,'global').eval();visual=torch.randn(2,512)
        a=model(visual,self.text,self.state);b=model(visual,self.text,self.state)
        torch.testing.assert_close(a['action'],b['action']);self.assertTrue((a['latent']==0).all());self.assertIsNone(a['mu'])
        with self.assertRaisesRegex(ValueError,'GT actions forbidden'):
            model(visual,self.text,self.state,actions=self.target,action_mask=self.mask)

    def test_checkpoint_rejects_timing_joint_and_visual_mismatch(self):
        model=ACT(self.cfg,'global');contract={'joint_names':['a','b'],'dt_s':.1}
        ckpt=dict(state_dict=model.state_dict(),model_config=self.cfg,visual_mode='global',contract=contract,contract_sha256=contract_id(contract))
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory)/'model.pt';torch.save(ckpt,p)
            load(p,expected_contract=contract,visual_mode='global')
            for other in ({'joint_names':['b','a'],'dt_s':.1},{'joint_names':['a','b'],'dt_s':.2}):
                with self.assertRaisesRegex(ValueError,'contract mismatch'):load(p,expected_contract=other)
            with self.assertRaisesRegex(ValueError,'visual path'):load(p,visual_mode='patch')

    def test_shared_layers_have_matched_initialization(self):
        torch.manual_seed(42);g=ACT(self.cfg,'global')
        torch.manual_seed(42);p=ACT(self.cfg,'patch')
        for name,value in g.state_dict().items():
            if not name.startswith('visual_proj.'):torch.testing.assert_close(value,p.state_dict()[name])

    def test_live_camera_mount_not_only_config_is_checked(self):
        urdf='<robot><joint name="camera_mount_joint"><origin xyz="0 -0.038 0.02" rpy="1 -1 0"/></joint></robot>'
        camera={'camera_xyz':'0 -0.038 0.02','camera_rpy':'1 -1 0'}
        assert_camera_mount(urdf,camera)
        with self.assertRaisesRegex(ValueError,'mount mismatch'):
            assert_camera_mount(urdf.replace('0.02','0.04'),camera)


class FrozenEncoderContract(unittest.TestCase):
    def test_real_local_clip_stays_frozen_under_parent_train(self):
        from vla.models.clip_encoder import FrozenCLIP
        import yaml
        cfg=yaml.safe_load((Path(__file__).resolve().parents[2]/'configs/vla/m2.yaml').read_text())
        torch.set_num_threads(2)
        encoder=FrozenCLIP(cfg['clip'])
        parent=torch.nn.ModuleDict({'clip':encoder});parent.train()
        self.assertFalse(encoder.training);self.assertFalse(encoder.clip.training)
        rgb=torch.zeros(1,3,224,224,dtype=torch.uint8)
        features=encoder.images(rgb);text=encoder.texts(['pick the red cube'])
        self.assertEqual(features['global'].shape,(1,512));self.assertEqual(features['patch'].shape,(1,49,768));self.assertEqual(text.shape,(1,512))
        self.assertFalse(features['global'].requires_grad);self.assertFalse(text.requires_grad)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in encoder.parameters()))
        with self.assertRaises(ValueError):encoder.images(rgb.float())


if __name__=='__main__':unittest.main()
