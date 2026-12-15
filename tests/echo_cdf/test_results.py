"""Independent checks on the published raw trials and artifact provenance."""
import json
from pathlib import Path
import unittest
from hashlib import sha256
import numpy as np
import pandas as pd
from implementations.echo_cdf.train import OUT, OLD
from implementations.echo_cdf.__main__ import replay

class Results(unittest.TestCase):
    def test_frozen_files(self):
        sel=json.loads((OUT/'selection.json').read_text())
        manifests=[(OUT,json.loads((OUT/'data_sha.json').read_text())),
                   (OUT/'models',sel['sha']),(Path('implementations/echo_cdf'),sel['code_sha']),
                   (OLD,json.loads((OLD/'runtime.json').read_text())['output_sha256'])]
        for folder, hashes in manifests:
            for name,h in hashes.items():
                self.assertEqual(sha256((folder/name).read_bytes()).hexdigest(),h,name)

    def test_raw_summary_and_cost(self):
        table=pd.read_csv(OUT/'metrics.csv').set_index(['split','policy'])
        for name,n in [('test',1600),('shift',800)]:
            data=pd.read_csv(OUT/f'{name}.csv.gz')
            self.assertEqual(len(data),n*176)
            self.assertEqual(data.key128.nunique(),n)
            self.assertTrue((data.tx_total_bytes==data.control_bytes+551*data.attempts+14*data.hops).all())
            self.assertTrue((data.backtracks<=1).all())
            for policy,x in data.groupby('policy'):
                stats=table.loc[(name,policy)]
                d=x.deadline.to_numpy()
                active=np.where(d[:,None]==0,np.array([25,35,50,100]),d[:,None])
                timely=x.delivered.to_numpy()[:,None]*(x.elapsed_ms.to_numpy()[:,None]<=active)
                self.assertAlmostEqual(100*timely.mean(),stats.ddr,places=6)
                self.assertAlmostEqual(100*x.delivered.mean(),stats.pdr,places=6)
                self.assertAlmostEqual(x.tx_total_bytes.mean()/timely.mean(),stats.tx_per_ontime,places=6)

    def test_replay_examples(self):
        self.assertTrue(replay('test',1584,25,42)['on_time'])
        self.assertFalse(replay('test',2376,25,42)['on_time'])
        self.assertTrue(replay('shift',41,35,2718)['verified'])
        with self.assertRaises(ValueError):replay('test',-1,25,42)

    def test_cluster_totals(self):
        tab=pd.read_csv(OUT/'bootstrap.csv')
        for s,n in [('test',1600),('shift',800)]:
            t=tab.query("split==@s and metric=='ddr' and method=='cdf1'")
            self.assertEqual(len(t),12)
            self.assertTrue((t.won+t.lost+t.tied==n).all())
            self.assertTrue(((t.adj_lo<=t.lo)&(t.adj_hi>=t.hi)).all())
            self.assertTrue(t[t.base=='stop'].adj_lo.iloc[0]>0)
            self.assertTrue(t[t.base=='rule1'].adj_lo.iloc[0]<0)
