"""One frozen CLIP for both visual paths and language, with explicit RGB contract."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F


class FrozenCLIP(nn.Module):
    def __init__(self,config,local_files_only=True):
        super().__init__()
        from transformers import CLIPModel,CLIPTokenizerFast
        self.config=dict(config)
        self.clip,info=CLIPModel.from_pretrained(config['model_id'],revision=config['revision'],
                          local_files_only=local_files_only,output_loading_info=True)
        if info['missing_keys'] or info['mismatched_keys'] or info['error_msgs']:
            raise ValueError('Incomplete CLIP checkpoint')
        self.tokenizer=CLIPTokenizerFast.from_pretrained(config['model_id'],revision=config['revision'],local_files_only=local_files_only)
        self.register_buffer('mean',torch.tensor(config['mean']).view(1,3,1,1))
        self.register_buffer('std',torch.tensor(config['std']).view(1,3,1,1))
        self.requires_grad_(False);self.train(False)

    def train(self,mode=True):
        # A parent policy.train() must never unfreeze/drop out the pretrained encoder.
        super().train(False)
        return self

    @torch.no_grad()
    def images(self,rgb):
        if rgb.dtype!=torch.uint8 or rgb.ndim!=4 or tuple(rgb.shape[1:])!=(3,224,224):
            raise ValueError('CLIP input must be unnormalized RGB uint8 [B,3,224,224]')
        x=(rgb.to(device=self.mean.device,dtype=torch.float32)/255-self.mean)/self.std
        v=self.clip.vision_model(pixel_values=x)
        global_=F.normalize(self.clip.visual_projection(v.pooler_output),dim=-1)
        patch=F.normalize(v.last_hidden_state[:,1:,:],dim=-1)
        if tuple(patch.shape[1:])!=(49,768) or global_.shape[1]!=512:raise ValueError('Wrong CLIP variant')
        return {'global':global_.detach(),'patch':patch.detach()}

    @torch.no_grad()
    def texts(self,languages):
        tokens=self.tokenizer(languages,return_tensors='pt',padding=True,truncation=True,max_length=77).to(self.mean.device)
        out=self.clip.text_model(**tokens)
        return F.normalize(self.clip.text_projection(out.pooler_output),dim=-1).detach()

    def state_hashes(self):
        return {name:hashlib.sha256(str((tensor.dtype,tuple(tensor.shape))).encode()+tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                for name,tensor in self.state_dict().items()}
