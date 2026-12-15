import unittest
from pathlib import Path
import numpy as np
from implementations.echo_cdf.policy import *
from implementations.echo_cdf.train import rows,OUT,OLD
from implementations.onward.world import Beacon
from implementations.onward.routing import candidates

class TestRadio(unittest.TestCase):
    def test_all_words(self):
        self.assertEqual(sum(unpack(c) is not None for c in range(256)),168)
        for h in range(1,8):
            for via in range(24):self.assertEqual(unpack(pack(h,via)),(h,via))
        for h,v in ((0,0),(8,1),(2,24),(1,-1)):
            with self.assertRaises(ValueError):pack(h,v)

    def test_split_horizon_and_overflow(self):
        w=RadioWorld.__new__(RadioWorld);w.words={};w.dst=3;w.cfg=Config()
        def msg(v,t,heard):
            return Beacon(v,t,np.zeros(3),np.zeros(3),frozenset(heard),{})
        a=msg(1,0,[2]); b=msg(2,-.3,[1])
        for old,answer in ((pack(2,1),0),(pack(2,3),pack(3,2)),(pack(7,3),0),(0,0)):
            w.words[2,-.3]=old
            w.encode_extra(a,{2:b})
            self.assertEqual(w.words[1,0],answer)
        w.encode_extra(msg(1,0,[3]),{3:msg(3,-.3,[])})
        self.assertEqual(w.words[1,0],0)
        w.encode_extra(msg(1,0,[3]),{3:msg(3,-.3,[1])})
        self.assertEqual(w.words[1,0],pack(1,3))

    def test_observation_invariance(self):
        found=0
        for row in rows('dev',2):
            w=RadioWorld(row)
            v=w.view(w.src,0,'local')
            seen=frozenset([w.src])
            a=candidates(v,'local',seen,None,w.cfg)
            if len(a)<2: continue
            for b in (0,1):
                x,s,_=features(v,seen,a,(0,0,0),b)
                rev,rs,_=features(v,seen,a[::-1],(0,0,0),b)
                np.testing.assert_allclose(x,rev[::-1],atol=2e-6)
                np.testing.assert_allclose(s,rs[::-1],atol=2e-6)
            from dataclasses import replace
            alt=replace(v,summaries=tuple((e,pack(1,w.dst)) for e,_ in v.summaries))
            np.testing.assert_array_equal(features(v,seen,a,(0,0,0),0)[0],features(alt,seen,a,(0,0,0),0)[0])
            found+=1
            if found>=4:break
        self.assertGreater(found,0)

    def test_time_and_byte_accounting(self):
        for r in list(rows('dev',1))[:10]:
            w=RadioWorld(r); old=World(r,w.cfg)
            self.assertEqual(run_episode(w,'local_R'),run_episode(old,'local_R'))
            for b in (False,True):
                z=evaluate(w,Rule(b))
                self.assertEqual(z['control_bytes'],old.control('local')+b*w.hello_count)
                self.assertEqual(z['tx_total_bytes'],z['control_bytes']+551*z['attempts']+14*z['hops'])
                self.assertLessEqual(z['backtracks'],1)
            # Alter only messages after injection. Current decisions remain unchanged.
            v=w.view(w.src,0,'local')
            w.rx[w.src].clear();w._views.clear()
            self.assertEqual(v.summaries,w.view(w.src,0,'local').summaries)

    def test_cdf(self):
        p=np.eye(22)
        self.assertGreater(values(p,25)[4]-values(p,25)[5],.99)
        self.assertGreater(values(p,0)[20],values(p,0)[21])
        self.assertTrue(np.all(values(p,35)>=values(p,25)))

    def test_disjoint(self):
        sets=[{r['key128'] for r in rows(s)} for s in ('train','dev','test','shift')]
        self.assertEqual(list(map(len,sets)),[3200,800,1600,800])
        self.assertEqual(len(set.union(*sets)),sum(map(len,sets)))

    def test_models(self):
        for b in (0,1):
            for seed in SEEDS:
                p=load_model(OUT/'models'/f'cdf_{b}_{seed}.npz')
                pred=predict(p,np.zeros((2,84)))
                self.assertEqual(pred.shape,(2,22))
                np.testing.assert_allclose(pred.sum(1),1,atol=1e-6)

if __name__=='__main__':unittest.main()
