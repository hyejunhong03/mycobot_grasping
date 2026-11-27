import numpy as np
import pytest
from vla.gripper_diagnostic_conditions import apply_open_margin,monitored_hold

def test_margin_preserves_arm_closed_and_mapping():
 a=np.arange(21,dtype=float).reshape(3,7);a[:,6]=[0,.5,1];b=apply_open_margin(a,margin_rad=.005)
 np.testing.assert_array_equal(a[:,:6],b[:,:6]);assert b[0,6]==0
 assert -.74+.89*b[2,6]==pytest.approx(.145);assert a[2,6]==1
 np.testing.assert_array_equal(apply_open_margin(a),a)
 with pytest.raises(ValueError):apply_open_margin(a,margin_rad=.89)

def test_hold_preserves_original_targets_and_offsets():
 a=np.ones((2,7));t=np.array([.15,.25]);b,u=monitored_hold(a,t)
 np.testing.assert_array_equal(b[:2],a);np.testing.assert_array_equal(u[:2],t)
 np.testing.assert_array_equal(b[-1],a[-1]);assert u[-1]==2.25
