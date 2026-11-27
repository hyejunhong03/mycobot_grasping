"""Recorder process failures must remain visible without per-message IPC polling."""
from types import SimpleNamespace
from unittest.mock import Mock,patch
import pytest
from vla.remote_recording import RemoteRecorder


def recorder(connection=None,alive=True):
    obj=RemoteRecorder.__new__(RemoteRecorder)
    obj.connection=connection or Mock(poll=Mock(return_value=False))
    obj.process=SimpleNamespace(is_alive=Mock(return_value=alive))
    obj.last_health_check=0.
    return obj


def test_dead_acquisition_process_is_reported():
    obj=recorder(alive=False)
    with pytest.raises(RuntimeError,match='process stopped'):obj.consume()


def test_writer_error_reaches_control_process():
    obj=recorder(Mock(poll=Mock(return_value=True),recv=Mock(return_value={'error':'disk full'})))
    with pytest.raises(RuntimeError,match='disk full'):obj.consume()


def test_health_polling_is_bounded_and_resumes():
    obj=recorder()
    with patch('vla.remote_recording.time.monotonic',side_effect=[1.,1.001,1.101]):
        obj.consume();obj.consume();obj.consume()
    assert obj.connection.poll.call_count==2


def test_close_error_still_reaps_child():
    obj=recorder(Mock(poll=Mock(return_value=True),recv=Mock(return_value={'error':'write failed'})))
    obj.process=Mock(is_alive=Mock(return_value=True));obj.closed=False
    with pytest.raises(RuntimeError,match='write failed'):obj.close()
    obj.process.terminate.assert_called_once()
    obj.connection.close.assert_called_once()
    assert obj.closed
