"""The E1 wait must require both completion signals and continue safety checks."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'experiments/vla'))
from m2_runtime import LearnedCollector
from vla.contracts import ContractError


class FakeRuntime:
    wait_checked = LearnedCollector.wait_checked
    wait_completed_chunk = LearnedCollector.wait_completed_chunk
    check = LearnedCollector.check

    def __init__(self,fault_at=None):
        self.sim=0.;self.fault=None;self.gate=NS(reset_required=False);self.fault_at=fault_at

    def spin_control_once(self):
        self.sim=round(self.sim+.05,8)
        if self.fault_at is not None and self.sim>=self.fault_at:
            self.fault={'reason':'measured_state_range'}


def test_early_result_does_not_skip_last_target_time():
    node=FakeRuntime();tx=NS(terminal=lambda:node.sim>=.15)
    node.wait_completed_chunk(tx,.30,NS(failure=lambda:None))
    assert node.sim==.30


def test_timestamp_alone_does_not_skip_controller_result():
    node=FakeRuntime();tx=NS(terminal=lambda:node.sim>=.40)
    node.wait_completed_chunk(tx,.30,NS(failure=lambda:None))
    assert node.sim==.40


def test_state_fault_interrupts_wait_before_second_target():
    node=FakeRuntime(fault_at=.10);tx=NS(terminal=lambda:node.sim>=.30)
    with pytest.raises(ContractError,match='measured_state_range'):
        node.wait_completed_chunk(tx,.30,NS(failure=lambda:None))
    assert node.sim==.10


def test_controller_failure_interrupts_wait():
    node=FakeRuntime();tx=NS(terminal=lambda:False)
    with pytest.raises(ContractError,match='controller_unexpected_controller_result'):
        node.wait_completed_chunk(tx,.30,NS(failure=lambda:'unexpected_controller_result'))
    assert node.sim<.30
