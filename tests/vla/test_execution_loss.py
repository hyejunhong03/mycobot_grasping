import torch
import pytest
from vla.models.act import loss
from vla.models.execution_loss import execution_weighted_loss


def test_uniform_and_padding_gradient():
    target=torch.zeros(2,4,7);mask=torch.tensor([[1,1,0,0],[1,1,1,1]],dtype=torch.bool)
    target[~mask]=float('nan');pred=torch.ones_like(target,requires_grad=True);out=dict(action=pred,mu=None,logvar=None)
    a=execution_weighted_loss(out,target,mask,weight=1);b=loss(out,target,mask)
    torch.testing.assert_close(a['total'],b['total']);a['total'].backward();assert (pred.grad[~mask]==0).all()


def test_masked_denominator_and_fourfold_gradient():
    target=torch.zeros(1,4,7);pred=torch.ones_like(target,requires_grad=True);mask=torch.tensor([[1,1,1,0]],dtype=torch.bool)
    out=dict(action=pred,mu=torch.ones(1,2),logvar=torch.zeros(1,2))
    a=execution_weighted_loss(out,target,mask);assert a['arm']==1 and a['gripper']==1 and a['kl']==1
    a['total'].backward();torch.testing.assert_close(pred.grad[0,1],4*pred.grad[0,0]);assert (pred.grad[0,3]==0).all()
    with pytest.raises(ValueError):execution_weighted_loss(out,target,mask,indices=(9,))
    with pytest.raises(ValueError):execution_weighted_loss(out,target,torch.zeros_like(mask))
