"""Training-only grouping and deterministic quota sampling; no extra policy inputs."""
import numpy as np
import torch


def correction_targets(q,actions,times,valid,start,end,seed,target,min_progress=1e-4):
    q=np.asarray(q);a=np.asarray(actions);target=np.asarray(target)[:6];seed=np.asarray(seed)[:6]
    before=np.linalg.norm(q[:,:6]-target,axis=-1)
    after=np.linalg.norm(a[...,:6]-target,axis=-1)
    direction=target-seed
    projection=((a[...,:6]-q[:,None,:6])*direction).sum(-1)
    return np.asarray(valid)&(times>start)&(times<=end+1e-9)&(after<before[:,None]-min_progress)&(projection>0)


class QuotaSampler:
    def __init__(self,groups,ratios,batch_size,device,seed=42):
        if len(groups)!=len(ratios) or not np.isclose(sum(ratios),1) or min(ratios)<=0:raise ValueError('Invalid proportions')
        if any(len(g)==0 for g in groups):raise ValueError('Empty sampling group')
        joined=np.concatenate(groups)
        if len(np.unique(joined))!=len(joined):raise ValueError('Groups must be disjoint')
        self.groups=[torch.as_tensor(g,device=device,dtype=torch.long) for g in groups]
        self.ratios=np.asarray(ratios);self.batch_size=batch_size;self.device=device
        self.generator=torch.Generator(device=device).manual_seed(seed);self.carry=np.zeros(len(groups));self.counts=np.zeros(len(groups),dtype=np.int64)
    def sample(self):
        wanted=self.ratios*self.batch_size+self.carry;counts=np.floor(wanted).astype(int)
        for i in np.argsort(-(wanted-counts),kind='stable')[:self.batch_size-counts.sum()]:counts[i]+=1
        self.carry=wanted-counts;self.counts+=counts
        ix=torch.cat([g[torch.randint(len(g),(int(n),),generator=self.generator,device=self.device)] for g,n in zip(self.groups,counts)])
        return ix[torch.randperm(len(ix),generator=self.generator,device=self.device)],counts
