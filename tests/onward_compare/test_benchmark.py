import unittest
import numpy as np
from unittest.mock import patch
from implementations.onward_compare import stop,external
from implementations.onward_compare.shared import *
from implementations.onward.routing import candidates,Candidate
from implementations.lite_globe.baselines.external_rl import candidate_feature_matrix

class SharedTests(unittest.TestCase):
    def test_split(self):
        rows=list(testing(100))
        ids={row['key128'] for row in rows}
        self.assertEqual(len(rows),3200)
        self.assertEqual(len(ids),1600)
        self.assertFalse(ids & {row['key128'] for row in training(200)})
        self.assertEqual(len({(row['key128'],row['hello']) for row in rows}),3200)

    def test_projected_distance(self):
        row=next(testing(1));w=simulate(row)
        v=w.view(w.src,0,'set1fixed')
        actions=candidates(v,'set1fixed',frozenset({w.src}),None,w.cfg)
        self.assertGreater(len(actions),1)
        obs=external.observation(actions,(0,0,0))
        feat,mask,_=candidate_feature_matrix(obs,N)
        for a in actions:
            self.assertTrue(mask[a.node])
            self.assertAlmostEqual(feat[a.node,1],a.feature[0]*R/SIDE,places=5)
            self.assertAlmostEqual(feat[a.node,5],a.feature[2],places=5)
        m,z=external.cached_batch([dict(matrix=feat,mask=mask)],N,'cpu')
        np.testing.assert_array_equal(m[0].numpy(),feat)
        np.testing.assert_array_equal(z[0].numpy(),mask)

    def test_threshold_and_stopping(self):
        ref=Candidate(0,1.,None,(0.,)*14)
        other=Candidate(1,.1,None,(.1,)*14)
        actions=[ref,other]
        state=(0,0,0)
        fake=(ref,[other],np.full((1,4),.10),np.array([.03]),np.full(4,.12))
        with patch.object(stop,'score_view',return_value=fake):
            for k in ['risk','stop','both']:
                self.assertEqual(stop.Stop(k,0,{})(actions,state),ref)
            early=stop.Stop('first',0,{})
            self.assertEqual(early(actions,state),other)
            self.assertEqual(early(actions,state),ref)
            self.assertEqual(stop.Stop('first',0,{})(actions,(1,25,0)),ref)

    def test_no_hidden_lookahead(self):
        w=simulate(next(testing(1)))
        baseline=run_episode(w,'local_R')
        self.assertEqual(baseline,run_episode(w,'local_R',ranker=lambda a,s:max(a,key=lambda x:x.z)))
        self.assertEqual(baseline['tx_total_bytes'],baseline['control_bytes']+
                         551*baseline['attempts']+14*baseline['hops'])

    def test_arithmetic(self):
        x=np.ones((8,4))
        model=stop.fit(x,np.zeros((8,5)),42)
        self.assertEqual(stop.predict(model,x).shape,(8,5))
