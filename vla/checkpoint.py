"""Checkpoint contract checks before ROS execution."""
import json
import torch
from vla.models.act import ACT


def assert_camera_mount(urdf,camera):
    import xml.etree.ElementTree as ET
    import numpy as np
    origin=ET.fromstring(urdf).find("joint[@name='camera_mount_joint']/origin")
    if origin is None:raise ValueError('Runtime camera mount missing')
    for field,key in [('xyz','camera_xyz'),('rpy','camera_rpy')]:
        actual=np.array(list(map(float,origin.get(field,'').split())))
        expected=np.array(list(map(float,camera[key].split())))
        if actual.shape!=(3,) or expected.shape!=(3,) or not np.allclose(actual,expected,atol=1e-9,rtol=0):
            raise ValueError('Runtime camera mount mismatch: '+field)


def contract_id(contract):
    import hashlib
    return hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def load(path,expected_contract=None,device='cpu',visual_mode=None):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    contract=checkpoint['contract']
    if contract_id(contract)!=checkpoint['contract_sha256']:raise ValueError('Checkpoint contract hash differs')
    if expected_contract is not None and contract!=expected_contract:raise ValueError('Checkpoint/runtime contract mismatch')
    if visual_mode is not None and visual_mode!=checkpoint['visual_mode']:raise ValueError('Wrong visual path checkpoint')
    model=ACT(checkpoint['model_config'],checkpoint['visual_mode']).to(device)
    model.load_state_dict(checkpoint['state_dict'],strict=True);model.eval()
    return model,checkpoint
