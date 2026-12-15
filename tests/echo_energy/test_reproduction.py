import json
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from implementations.echo_energy.__main__ import replay
from implementations.echo_energy.core import OUT
from implementations.echo_energy.recover import Redirect
from implementations.echo_cdf.experiment import digest

class Reproduction(unittest.TestCase):
    def test_lock(self):
        for name,h in json.loads((OUT/'manifest.json').read_text()).items():
            self.assertEqual(digest(OUT/name),h,name)

    def test_eligibility(self):
        pi=Redirect(None,25,('fit',.35,.12),{})
        a,b,c=[SimpleNamespace(node=x) for x in (1,2,3)]
        view=SimpleNamespace(u=0,records=[(1,),(2,),(3,)],summaries=[(set(),0),({0},0),(set(),0)])
        self.assertEqual(pi.on_retry(view,[a,b,c],{0},1,{1},(0,6,0)),2)
        self.assertEqual(pi.on_retry(view,[a,b,c],{0},2,{1,2},(0,13,0)),2)
        self.assertEqual(pi.on_retry(view,[a],{0},1,{1},(0,6,0)),1)
        self.assertEqual(pi.changes,1)

    def test_route_replay(self):
        self.assertTrue(replay(35,25,42)['verified'])
        self.assertTrue(replay(3200,35,2718)['verified'])
        with self.assertRaises(ValueError):replay(-1)

    def test_matched(self):
        iv=pd.read_csv(OUT/'intervals.csv')
        main=iv[iv.abs_adj_lo.notna()]
        self.assertEqual(len(main),4)
        for r in main.itertuples():
            if r.metric=='ddr':
                self.assertGreater(r.abs_adj_lo,0)
                self.assertEqual(r.wins+r.ties+r.losses,1600 if r.split=='regular' else 800)
            else:self.assertLess(r.abs_adj_hi,0)

    def test_ratio(self):
        m=pd.read_csv(OUT/'metrics.csv')
        self.assertEqual(len(m),42)
        np.testing.assert_allclose(m.radio_per_ontime,100*m.total_mj/m.ddr)
        np.testing.assert_allclose(m.good_bits_per_j,4096*1000/m.radio_per_delivery)
        np.testing.assert_allclose(m.total_mj,m.control_mj+m.air_mj)
        self.assertTrue((m.radio_per_ontime>=m.radio_per_delivery).all())
        self.assertTrue((m.fixed_per_ontime>=m.radio_per_ontime).all())

    def test_retry_budget(self):
        z=pd.read_csv(OUT/'followup.csv.gz',usecols=['mode','block','attempts','hops','retries','redirects','delivered'])
        self.assertEqual(len(z),768000)
        self.assertTrue((z.redirects<=z.retries).all())
        self.assertTrue((z.redirects[z['mode']!='redirect']==0).all())
        self.assertTrue((z.redirects>0).any())
        self.assertTrue((z.attempts<=3*(z.hops+1-z.delivered)).all())
        self.assertTrue((z.retries<=2*(z.attempts-z.retries)).all())

if __name__=='__main__':unittest.main()
