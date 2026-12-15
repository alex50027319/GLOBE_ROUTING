import unittest
import numpy as np
from implementations.onward.world import World
from implementations.onward.routing import ARMS,run_episode,Candidate
from implementations.onward.rollout import features,Critic,fit,new_rows,utility,samples
from implementations.onward.experiment import keys

class TestRollouts(unittest.TestCase):
    def test_different_splits(self):
        ids=[{r['key128'] for r in new_rows(s,n)} for s,n in [
            ('rollout_train',200),('rollout_validation',200),('rollout_stress',100)]]
        held={r['key128'] for s in ('dev','sizing','confirm') for r in keys(s)}
        self.assertEqual(len(set.union(held,*ids)),22000)

    def test_reference(self):
        row=next(new_rows('rollout_train',1))
        w=World(row)
        for arm in ARMS:
            trace=[]
            res=run_episode(w,arm,record=trace)
            self.assertGreaterEqual(utility(res),-.7)
            for prefix,actions,state,chosen in trace:
                ref,others,x=features(actions,state)
                self.assertEqual(ref.node,chosen)
                self.assertTrue(np.isfinite(x).all())
                self.assertEqual(run_episode(w,arm,force=prefix+(chosen,)),res)
        self.assertEqual(utility(dict(delivered=1,deadline_met=1,attempts=0,backtracks=0)),1.2)

    def test_permutation(self):
        g=np.random.default_rng(44)
        actions=[Candidate(i,i*.1,None,tuple(g.random(14))) for i in range(5)]
        state=(4,16,0)
        ref,a,x=features(actions,state)
        ref2,a2,x2=features(actions[::-1],state)
        self.assertEqual(ref.node,ref2.node)
        np.testing.assert_allclose(x,x2[::-1],atol=1e-10)
        y=np.ones(len(x))
        ws=[fit(x,y,i,epochs=2) for i in range(3)]
        net=Critic([np.stack(p) for p in zip(*ws)])
        self.assertEqual(net(actions,state),net(actions[::-1],state))

    def test_no_duplicate_trajectory(self):
        for poprow in list(new_rows('rollout_train',1))[::4]:
            w=World(poprow)
            for arm in ARMS:
                r=run_episode(w,arm)
                path=r['route'].split('-')
                if r['terminal_reason'] not in ('loss','range'):
                    self.assertEqual(len(path)-len(set(path)),r['backtracks'])
                self.assertLessEqual(len(path)-len(set(path)),1)
                self.assertEqual(r['tx_total_bytes'],r['control_bytes']+r['data_and_ack_bytes'])
                self.assertLessEqual(r['deadline_met'],r['delivered'])
