import unittest
import numpy as np
from implementations.onward.world import Config, World, LocalView, FRAME_BYTES, ACK_BYTES, lifetime
from implementations.onward.routing import ARMS, candidates, run_episode
from implementations.onward.experiment import keys

class Fixed:
    """A line with a tempting terminal and a longer usable branch."""
    def __init__(self,arq=3):
        self.key='00000000000000000000000000000001'
        self.src,self.dst,self.initial=0,4,True
        self.cfg=Config(arq=arq)
        self.neighbors=((1,2),(0,),(0,3),(2,4),(3,))
        self.xy=[np.array([float(x),0.,0.]) for x in (0,100,60,180,300)]
    def view(self,u,t,kind):
        return LocalView(t,u,4,self.xy[u],np.zeros(3),self.xy[4],tuple(
            (v,0.,self.xy[v],np.zeros(3),b'') for v in self.neighbors[u]))
    def transmit(self,u,v,start_ms,attempt):
        return 'ok'
    def control(self,kind):
        return 100

class TestEnvironment(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(lifetime(np.array([100,0,0]),np.array([10,0,0])),5)
        self.assertEqual(lifetime(np.array([160,0,0]),np.zeros(3)),0)
        self.assertEqual(lifetime(np.array([0,0,0]),np.zeros(3)),60)

    def test_recovery(self):
        w=Fixed()
        no=run_episode(w,'local')
        yes=run_episode(w,'local_R')
        self.assertEqual(no['terminal_reason'],'no_exit')
        self.assertEqual(yes['route'],'0-1-0-2-3-4')
        self.assertEqual((yes['backtracks'],yes['delivery_ms']),(1,25))
        self.assertEqual(yes['tx_total_bytes'],100+5*(FRAME_BYTES+ACK_BYTES))
        w.cfg=Config(ttl=4)
        self.assertEqual(run_episode(w,'local_R')['terminal_reason'],'ttl')

    def test_arq(self):
        w=Fixed()
        w.transmit=lambda u,v,t,a:'loss'
        r=run_episode(w,'local_R')
        self.assertEqual((r['attempts'],r['elapsed_ms'],r['tx_total_bytes']),(3,18,100+3*FRAME_BYTES))
        self.assertEqual(r['delivery_ms'],'')
        w.transmit=lambda u,v,t,a:'ok' if a==2 else 'loss'
        w.cfg=Config(deadline_ms=89)
        r=run_episode(w,'local_R')
        self.assertEqual((r['delivered'],r['deadline_met'],r['elapsed_ms']),(1,0,90))

    def test_one_way_and_determinism(self):
        row=keys('dev',1)[1]
        w=World(row,Config(hello_loss=1.))
        for kind in ARMS:
            r=run_episode(w,kind)
            self.assertEqual(r['attempts'],0)
            self.assertEqual(r['terminal_reason'],'no_exit')
        w=World(row)
        runs={arm:run_episode(w,arm) for arm in ARMS}
        w2=World(row)
        self.assertEqual(runs,{a:run_episode(w2,a) for a in reversed(ARMS)})
        self.assertEqual(w.control('set1')-w.control('local'),w.hello_count)
        self.assertEqual(w.control('top2')-w.control('local'),4*w.hello_count)

    def test_hidden_state(self):
        w=World(keys('dev',1)[0])
        u=w.src
        view=w.view(u,0,'set1')
        args=('set1',frozenset({u}),None,w.cfg)
        before=candidates(view,*args)
        self.assertGreater(len(before),0)
        w.p[50:,np.arange(24)!=u,:]=1e6
        w.loss=1.
        self.assertEqual(candidates(view,*args),before)
        self.assertTrue(all(type(r[-1]) is bytes and len(r[-1])==1 for r in view.records))

    def test_splits(self):
        groups=[{x['key128'] for x in keys(s)} for s in ('dev','sizing','confirm')]
        self.assertEqual([len(s) for s in groups],[400,1600,12000])
        self.assertEqual(len(set.union(*groups)),14000)
