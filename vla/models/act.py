"""ACT-style CVAE action chunk policy with switchable CLIP visual tokens.

Independent implementation following the ACT CVAE/query-decoder design. Outputs
absolute normalized joint positions plus bounded gripper fraction, never deltas.
"""
import math
import torch
from torch import nn


def sine_positions(length,width):
    p=torch.arange(length,dtype=torch.float32)[:,None]
    rate=torch.exp(torch.arange(0,width,2,dtype=torch.float32)*(-math.log(10000.)/width))
    result=torch.zeros(length,width);result[:,0::2]=torch.sin(p*rate);result[:,1::2]=torch.cos(p*rate)
    return result


class ACT(nn.Module):
    def __init__(self,config,visual_mode):
        super().__init__()
        if visual_mode not in ('global','patch'):raise ValueError('visual_mode must be global or patch')
        self.config=dict(config);self.visual_mode=visual_mode
        d=config['d_model'];h=config['horizon'];z=config['latent_dim'];heads=config['heads'];ff=config['feedforward'];drop=config['dropout']
        if d%4:raise ValueError('d_model must be divisible by four')
        def encoder(n):
            layer=nn.TransformerEncoderLayer(d,heads,ff,dropout=drop,batch_first=True,norm_first=True,activation='gelu')
            return nn.TransformerEncoder(layer,n,norm=nn.LayerNorm(d),enable_nested_tensor=False)
        # Construct shared components first so identical seeds give identical shared initialization.
        self.state_proj=nn.Sequential(nn.Linear(7,128),nn.GELU(),nn.Linear(128,d))
        self.text_proj=nn.Linear(512,d)
        self.modality=nn.Parameter(torch.randn(4,d)*.02)
        self.context=encoder(config['context_layers'])
        self.decoder=nn.TransformerDecoder(nn.TransformerDecoderLayer(d,heads,ff,dropout=drop,batch_first=True,norm_first=True,activation='gelu'),config['decoder_layers'],norm=nn.LayerNorm(d))
        self.queries=nn.Parameter(torch.randn(h,d)*.02)
        self.action_head=nn.Linear(d,7)
        self.posterior=encoder(config['posterior_layers'])
        self.posterior_cls=nn.Parameter(torch.randn(1,1,d)*.02)
        self.posterior_action=nn.Linear(7,d);self.posterior_state=nn.Linear(7,d)
        self.posterior_stats=nn.Linear(d,z*2);self.latent_proj=nn.Linear(z,d)
        self.register_buffer('posterior_position',sine_positions(h+2,d))
        xy=sine_positions(7,d//2)
        self.register_buffer('patch_position',torch.cat([xy[:,None,:].expand(7,7,d//2),xy[None,:,:].expand(7,7,d//2)],dim=-1).reshape(49,d))
        self.visual_proj=nn.Linear(512 if visual_mode=='global' else 768,d)
        # Optional training supervisor shares the exact visual tokens used by ACT.
        # It never feeds object coordinates into the action decoder.
        if config.get('visual_xy_aux', False):
            if visual_mode != 'patch':raise ValueError('XY auxiliary requires patch features')
            with torch.random.fork_rng(devices=[]):
                self.visual_xy_head=nn.Sequential(nn.Flatten(1),nn.Linear(49*d,128),nn.GELU(),nn.Linear(128,2))

    def encode_posterior(self,state,actions,mask):
        b=len(state);h=self.config['horizon']
        if actions.shape!=(b,h,7) or mask.shape!=(b,h) or mask.dtype!=torch.bool:raise ValueError('Posterior chunk/mask contract')
        if not mask.any(1).all():raise ValueError('All-padding samples must be excluded from training')
        # Exclude padded values BEFORE projection, including arbitrary/NaN padding.
        safe=torch.where(mask[...,None],actions,torch.zeros_like(actions))
        tokens=torch.cat([self.posterior_cls.expand(b,-1,-1),self.posterior_state(state)[:,None,:],self.posterior_action(safe)],dim=1)+self.posterior_position
        padding=torch.cat([torch.zeros(b,2,dtype=torch.bool,device=state.device),~mask],dim=1)
        stats=self.posterior_stats(self.posterior(tokens,src_key_padding_mask=padding)[:,0])
        return stats.chunk(2,dim=-1)

    def forward(self,visual,text,state,*,actions=None,action_mask=None,state_token_mask=None):
        b=len(state);d=self.config['d_model'];h=self.config['horizon']
        if state.shape!=(b,7) or text.shape!=(b,512):raise ValueError('State/text shape')
        expected=(b,512) if self.visual_mode=='global' else (b,49,768)
        if visual.shape!=expected:raise ValueError('Visual feature contract')
        if actions is not None and not self.training:raise ValueError('GT actions forbidden in evaluation')
        if (actions is None)!=(action_mask is None):raise ValueError('Actions and mask must be supplied together')
        mu=logvar=None
        if actions is not None:
            mu,logvar=self.encode_posterior(state,actions,action_mask)
            z=mu+torch.randn_like(mu)*torch.exp(.5*logvar)
        else:
            z=state.new_zeros(b,self.config['latent_dim'])
        v=self.visual_proj(visual)
        if self.visual_mode=='global':v=v[:,None,:]
        else:v=v+self.patch_position
        st=self.state_proj(state)
        if state_token_mask is not None:
            if not self.training:raise ValueError('State token masking is training-only')
            if state_token_mask.shape!=(b,) or state_token_mask.dtype!=torch.bool:raise ValueError('State mask shape/type')
            st=st.masked_fill(state_token_mask[:,None],0.)
        tokens=torch.cat([v+self.modality[0],self.text_proj(text)[:,None,:]+self.modality[1],
                          st[:,None,:]+self.modality[2],self.latent_proj(z)[:,None,:]+self.modality[3]],dim=1)
        memory=self.context(tokens)
        decoded=self.decoder(self.queries[None,:,:].expand(b,h,d),memory,
                             tgt_key_padding_mask=~action_mask if action_mask is not None else None)
        raw=self.action_head(decoded)
        prediction=torch.cat([raw[...,:6],raw[...,6:].sigmoid()],dim=-1)
        result={'action':prediction,'mu':mu,'logvar':logvar,'latent':z,'context_tokens':tokens.shape[1]}
        if hasattr(self,'visual_xy_head'):result['visual_xy']=self.visual_xy_head(v)
        return result

    @torch.no_grad()
    def predict(self,visual,text,state):
        if self.training:raise ValueError('Call eval() before predict()')
        return self(visual,text,state)['action']


def loss(output,target,mask,gripper_weight=1.,kl_weight=10.):
    if mask.dtype!=torch.bool or not mask.any():raise ValueError('No valid loss targets')
    error=(output['action'][mask]-target[mask]).abs()
    arm=error[:,:6].mean();gripper=error[:,6].mean()
    mu,lv=output['mu'],output['logvar']
    kl=arm.new_zeros(()) if mu is None else (-.5*(1+lv-mu.square()-lv.exp()).sum(-1)).mean()
    return dict(total=arm+gripper_weight*gripper+kl_weight*kl,arm=arm,gripper=gripper,kl=kl)
