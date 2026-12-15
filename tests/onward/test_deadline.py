import unittest
from unittest.mock import patch
import numpy as np
from implementations.onward import deadline as dl, bridge
from implementations.onward.routing import Candidate
from implementations.onward.rollout import features


class TestDeadline(unittest.TestCase):
    def test_inclusive_cutoff(self):
        r=dict(delivered=1,elapsed_ms=35,attempts=5,backtracks=1)
        np.testing.assert_allclose(dl.returns(r),[.12,1.12,1.12,1.12])
        r['delivered']=0
        np.testing.assert_allclose(dl.returns(r),[-.08]*4)

    def test_one_intervention(self):
        actions=[Candidate(i,float(-i),None,(0.,)*14) for i in (0,1)]
        w=features(actions,(0,0,0))[2].shape[1]
        params=[np.zeros((1,w)),np.ones((1,w)),np.zeros((1,w,2)),np.zeros((1,2)),
                np.zeros((1,2,4)),np.array([[1.,-1.,1.,0.]])]
        with patch.object(dl,'params',params,create=True):
            rule=dl.Rule(0)
            self.assertEqual(rule(actions,(0,0,0)).node,1)
            self.assertEqual(rule(actions,(1,5,0)).node,0)
            self.assertEqual(dl.Rule(0)(actions,(4,25,0)).node,0)
            self.assertEqual(dl.Rule(1)(actions,(0,0,0)).node,0)

    def test_bridge_controls(self):
        def c(i,z,age):
            return Candidate(i,z,None,(0.,0.,0.,age)+(0.,)*10)
        actions=[c(0,1.,.9),c(1,.5,.2),c(2,.49,.1)]
        self.assertEqual(bridge.fresh(actions,(0,0,0)).node,1)
        rows=list(bridge.cases())
        self.assertEqual(len(rows),2000)
        self.assertEqual({(r['population'],r['generator']) for r in rows},{('bottleneck','B')})
        self.assertEqual(len({r['key128'] for r in rows}),2000)
