"""W1 reconstruction weighting. Original ACT loss and executor stay unchanged."""
import torch
from vla.models.act import loss


def execution_weighted_loss(output,target,mask,gripper_weight=1.,kl_weight=10.,indices=(1,2),weight=4.):
    if weight<=0 or not torch.isfinite(torch.tensor(weight)):raise ValueError('Invalid weight')
    if len(set(indices))!=len(indices) or any(i<0 or i>=target.shape[1] for i in indices):raise ValueError('Invalid horizon indices')
    base=loss(output,target,mask,gripper_weight,kl_weight)
    weights=target.new_ones(target.shape[1]);weights[list(indices)]=weight
    valid_weights=weights.expand_as(mask)[mask];error=(output['action'][mask]-target[mask]).abs()
    denominator=valid_weights.sum()
    arm=(error[:,:6].mean(-1)*valid_weights).sum()/denominator
    gripper=(error[:,6]*valid_weights).sum()/denominator
    return dict(total=arm+gripper_weight*gripper+kl_weight*base['kl'],arm=arm,gripper=gripper,kl=base['kl'])
