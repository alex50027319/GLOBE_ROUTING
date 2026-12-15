import unittest
import json
from pathlib import Path
import numpy as np
import pandas as pd
from implementations.echo_energy.core import extra_features, load_model, predict, values
from implementations.onward.routing import candidates
from implementations.onward.world import Config, LocalView
from implementations.echo_ns3.analyze import validate, stats, OUT, sha

class Check(unittest.TestCase):
    def test_inference(self):
        data=np.loadtxt(Path(__file__).with_name('inference.txt'))
        seen=frozenset([0,1])
        records=[]
        for i,age,p,v in [(2,.125,[205,110,18],[6,2,1]),(3,.25,[174,80,10],[-3,-1,1]),
                          (4,1.2,[221,95,12],[4,-2,0])]:
            records.append((i,age,np.array(p)+age*np.array(v),np.array(v),b''))
        info=tuple((frozenset(e),w) for e,w in [([0,7,4],39),([1,5],65),([0,5],69)])
        view=LocalView(2,0,7,np.array([100.,90,15]),np.array([3.,1,0]),np.array([330.,90,20]),records,info)
        acts=candidates(view,'local',seen,1,Config())
        x,s=extra_features(view,seen,acts,(1,2,0))
        np.testing.assert_allclose(x,data[:,:91],atol=1e-6)
        np.testing.assert_allclose(s,data[:,-1],atol=1e-6)
        for j,seed in enumerate([42,77,123,314,2718]):
            model=load_model(Path('review/EchoEnergy/models')/f'cdf_1_{seed}.npz')
            np.testing.assert_allclose(values(predict(model,x),6),data[:,91+j],atol=1e-6)

    def test_dev(self):
        keys=pd.read_csv(OUT/'dev_keys.csv')
        x=pd.read_csv(OUT/'dev.csv.gz')
        df=validate(x,keys,4)
        for bad in [x.iloc[:-1],pd.concat([x,x.iloc[[0]]]),x.assign(delivered=42)]:
            with self.assertRaises(AssertionError):validate(bad,keys,4)
        failure=stats(df[df.delivered==0])
        self.assertTrue(np.isnan(failure['p95_ms']))
        self.assertTrue(np.isnan(failure['j_timely']))

    def test_paired(self):
        df=validate(pd.concat([pd.read_csv(OUT/f'{s}.csv.gz') for s in ['test','wide']],ignore_index=True),
                    pd.read_csv(OUT/'test_keys.csv'),48,True)
        table=pd.read_csv(OUT/'metrics.csv').set_index(['channel','policy'])
        for name,g in df.groupby(['channel','policy']):
            for k,v in stats(g).items():
                np.testing.assert_allclose(v,table.loc[name,k],rtol=1e-7,equal_nan=True)
        x=pd.read_csv(OUT/'intervals.csv')
        self.assertEqual(x.primary.sum(),4)
        for r in x[x.primary].itertuples():
            self.assertAlmostEqual(r.difference,table.at[(r.channel,'rescue'),'ddr8']-
                                   table.at[(r.channel,r.reference),'ddr8'],places=5)
            self.assertEqual(r.coverage,.9875)

    def test_followup(self):
        from implementations.echo_ns3.analyze import EXTRA
        d=validate(pd.read_csv(OUT/'extra.csv.gz'),pd.read_csv(OUT/'extra_keys.csv'),24,policies=EXTRA)
        by_method={m:g.sort_values(['seed','channel']).reset_index(drop=True) for m,g in d.groupby('policy')}
        ref=by_method['rescue']
        new=by_method['adaptive']
        hard=ref.channel!='soft'
        cols=[f'd{i}' for i in range(12)]+['attempts','duplicates','data_frames','total_j']
        pd.testing.assert_frame_equal(ref.loc[hard,cols],new.loc[hard,cols])
        self.assertGreater(new.loc[~hard,'ok8'].sum(),ref.loc[~hard,'ok8'].sum())

    def test_hashes(self):
        for name,digest in json.loads((OUT/'manifest.json').read_text())['sha256'].items():
            self.assertEqual(sha(Path(name)),digest,name)

if __name__=='__main__':unittest.main()
