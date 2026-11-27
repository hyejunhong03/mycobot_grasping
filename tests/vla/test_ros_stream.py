import unittest
from concurrent.futures import Future
from types import SimpleNamespace as NS
from vla.ros_stream import Transaction

def result(status=4,code=0):return NS(status=status,result=NS(error_code=code,error_string=''))
class Handle:
    def __init__(self,accepted=True):self.accepted=accepted;self.result=Future();self.cancel_calls=0
    def get_result_async(self):return self.result
    def cancel_goal_async(self):
        self.cancel_calls+=1
        if not self.result.done():self.result.set_result(result(5))
        f=Future();f.set_result(None);return f
class Client:
    def __init__(self):self.future=Future()
    def send_goal_async(self,g):return self.future
class StreamingTransactions(unittest.TestCase):
    def setup_tx(self):
        self.clients=[Client(),Client()];self.owner=NS(clients=self.clients,node=NS(sim=1.))
        return Transaction(self.owner,[None,None],0)
    def accept(self,i,h):self.clients[i].future.set_result(h)
    def test_partial_rejection_is_failure_and_accepted_peer_cancels(self):
        tx=self.setup_tx();h=Handle();self.accept(0,h);self.accept(1,Handle(False));self.assertEqual(tx.failure(),'partial_rejection')
        tx.cancel();self.assertEqual(h.cancel_calls,1);self.assertTrue(tx.summary()['cancel_verified'])
    def test_acceptance_after_abort_is_cancelled(self):
        tx=self.setup_tx();tx.cancel();h0=Handle();h1=Handle();self.accept(0,h0);self.accept(1,h1)
        self.assertEqual([h0.cancel_calls,h1.cancel_calls],[1,1]);self.assertTrue(tx.summary()['cancel_verified'])
    def test_superseded_cancellation_distinguished_from_unexpected(self):
        tx=self.setup_tx();h0=Handle();h1=Handle();self.accept(0,h0);self.accept(1,h1);h0.result.set_result(result(5));h1.result.set_result(result(4))
        self.assertEqual(tx.failure(),'unexpected_controller_result');tx.superseded=True;self.assertIsNone(tx.failure());self.assertTrue(tx.summary()['ok'])
    def test_error_result_is_never_hidden_by_replacement(self):
        tx=self.setup_tx();h0=Handle();h1=Handle();self.accept(0,h0);self.accept(1,h1);tx.superseded=True;h0.result.set_result(result(6,-4))
        self.assertEqual(tx.failure(),'unexpected_controller_result')
    def test_cancelled_status_does_not_hide_controller_error(self):
        tx=self.setup_tx();h0=Handle();h1=Handle();self.accept(0,h0);self.accept(1,h1);tx.superseded=True;h0.result.set_result(result(5,-4))
        self.assertEqual(tx.failure(),'unexpected_controller_result')
if __name__=='__main__':unittest.main()
