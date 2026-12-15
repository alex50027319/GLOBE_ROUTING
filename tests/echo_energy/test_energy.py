import unittest
import json
import numpy as np
import pandas as pd
from implementations.echo_energy.core import (OUT, ORIGINAL, Meter, Rule, forward, split_rows, SEEDS,
    tx_mj, rx_mj, load_model, Tuned)
from implementations.echo_energy.evaluate import DirectedMeter, check
from implementations.echo_cdf.policy import RadioWorld, evaluate
from implementations.onward.world import R, N
from implementations.echo_energy.analyze import summarize

class Tests(unittest.TestCase):
    def setUp(self):
        self.row=next(split_rows('dev'))

    def test_radio_paper(self):
        self.assertAlmostEqual(tx_mj(1000,15),.58)
        self.assertAlmostEqual(rx_mj(1000),.4)
        self.assertAlmostEqual(tx_mj(1000,100),8.4)
        self.assertAlmostEqual(tx_mj(1000,100)*2+rx_mj(1000),17.2)
        self.assertAlmostEqual(tx_mj(1000,300),tx_mj(1000,R))

    def test_original_parity(self):
        for row in list(split_rows('dev'))[::239]:
            w=Meter(row)
            before=evaluate(RadioWorld(row),Rule(1))
            after=forward(w,Rule(1))
            self.assertEqual(before,{k:after[k] for k in before})
            self.assertLessEqual(after['air_mj'],after['constant_mj']+1e-8)
            self.assertLessEqual(w.listeners,w.hello_count*(N-1))
            self.assertEqual(after,forward(w,Rule(1)))

    def test_zero_mask_same_route(self):
        a=Meter(self.row);b=DirectedMeter(self.row,0.)
        a.profile=b.profile=(2.,False)
        self.assertEqual(forward(a,Rule(True)),forward(b,Rule(True)))

    def test_no_remote_observation(self):
        a=DirectedMeter(self.row,1.)
        a.profile=(2.,False)
        self.assertTrue(all(not a.view(i,90,'local').records for i in range(N)))
        r=forward(a,Rule(True))
        self.assertEqual((r['attempts'],r['air_mj'],r['delivered']),(0,0.,0))
        self.assertGreater(r['control_mj'],0)

    def test_retention_and_time(self):
        w=Meter(self.row)
        for i in range(N):
            w.profile=ORIGINAL
            a=w.view(i,0,'local')
            w.profile=(2.,False)
            b=w.view(i,0,'local')
            self.assertTrue(set(r[0] for r in a.records)<=set(r[0] for r in b.records))
            self.assertTrue(all(0<=r[1]<=2 for r in b.records))
            for r,info in zip(b.records,b.summaries):
                self.assertIn(r[0],w.base[i])
                self.assertEqual(info[0],w.base[i][r[0]].echo)
        w.rx=[[] for _ in range(N)]
        w.views.clear()
        self.assertEqual(w.view(i,0,'local').summaries,b.summaries)

    def test_directional_loss_and_retry(self):
        w=DirectedMeter(self.row,.25)
        for u in range(N):
            for v in range(N):
                if u!=v and not w.hello_mask[u,v]:
                    self.assertNotIn(u,w.base[v])
                    self.assertFalse(any(msg.v==u for msg in w.rx[v]))
                    self.assertNotEqual(w.transmit(u,v,0,0),'ok')
                    self.assertNotEqual(w.transmit(u,v,6,1),'ok')
                    self.assertGreater(w.air,0)
                    self.assertEqual(w.retries,1)
                    return
        self.fail('no asymmetric link')

    def test_verify_models(self):
        check()
        for s in SEEDS:
            model=load_model(OUT/f'models/cdf_1_{s}.npz')
            self.assertEqual(len(model[0]),91)
            self.assertTrue(all(np.all(np.isfinite(p)) for p in model))

    def test_lock_matches_validation(self):
        cfg=json.loads((OUT/'selection.json').read_text())
        for name in ('cache','score'):
            x=pd.read_csv(OUT/f'{name}_dev.csv').query("split=='equal'")
            expected=x[x.ddr>=x.ddr.max()-.15].sort_values(['mj_on','ddr'],ascending=[True,False]).iloc[0]
            self.assertTrue(expected.selected)
            self.assertEqual(expected.config,str(tuple(cfg['profile' if name=='cache' else 'setting'])))

    def test_split_counts(self):
        a=[{r['key128'] for r in split_rows(p)} for p in ('train','dev','test')]
        self.assertEqual([len(x) for x in a],[3200,1200,2400])
        self.assertEqual(len(set.union(*a)),6800)

if __name__=='__main__':unittest.main()
