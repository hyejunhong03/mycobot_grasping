import numpy as np
import pytest
from vla.data.balanced import QuotaSampler,correction_targets

@pytest.mark.parametrize('ratios',[[.5,.3,.2],[.7,.2,.1]])
def test_exact_long_run_quotas_disjoint_groups_and_determinism(ratios):
    groups=[np.arange(0,5),np.arange(5,9),np.arange(9,20)]
    a=QuotaSampler(groups,ratios,64,'cpu');b=QuotaSampler(groups,ratios,64,'cpu')
    seen=np.zeros(3,int)
    for i in range(3000):
        ix,counts=a.sample();assert len(ix)==64 and counts.sum()==64
        seen+=np.bincount(np.where(ix.numpy()<5,0,np.where(ix.numpy()<9,1,2)),minlength=3)
        if i<5:assert np.array_equal(ix,b.sample()[0])
    assert np.array_equal(seen,np.array(ratios)*3000*64)
    with pytest.raises(ValueError):QuotaSampler([np.arange(2),np.arange(2)],[.5,.5],64,'cpu')

def test_time_membership_alone_does_not_make_a_recovery_label():
    q=np.zeros((4,7));q[:,0]=.01;a=np.tile(q[:,None,:],(1,3,1));a[0,:,0]=[.009,.006,.003];a[2,:,0]=[.011,.012,.013];a[3,:,0]=[.009,.006,.003]
    times=np.tile([.2,.4,.6],(4,1));times[3]=[.9,1,1.1];valid=np.ones((4,3),bool)
    mask=correction_targets(q,a,times,valid,0,.8,q[0],np.zeros(7))
    assert mask[0].all() and not mask[1:].any()
    valid[0,1]=False;assert not correction_targets(q,a,times,valid,0,.8,q[0],np.zeros(7))[0,1]
