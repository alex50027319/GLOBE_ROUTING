from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import json
from implementations.echo_rl import analyze
from implementations.echo_rl.fit import data,load_raw
from implementations.echo_rl.select_model import checked,read,OUT,sha
from implementations.echo_rl.simulate import FIELDS

class Regression(unittest.TestCase):
    def test_forks(self):
        summary=analyze.training_stats()
        self.assertEqual(summary.states.sum(),21672)
        self.assertEqual(summary.returns.sum(),62375)
        x=load_raw('round1')[:5].copy()
        x[0,147]=-1
        with self.assertRaises(AssertionError):data(x)
        x=load_raw('round1')[:5].copy()
        x[0,0]=530000
        with self.assertRaises(AssertionError):data(x)

    def test_reward(self):
        buff=load_raw('round1')[:1].copy()
        buff[0,147:156]=[8.,4,1,8.01,5,2,0,4,0]
        buff[0,159]=7
        x,r,m=data(buff)
        self.assertEqual(x.shape,(1,144))
        np.testing.assert_allclose(r[0],[1.13,.10798,-.016],atol=1e-6)

    def test_export(self):
        raw=load_raw('round1')[:24,3:147]
        check=np.loadtxt(Path(__file__).with_name('q_values.txt'))
        block=np.fromfile(OUT/'models/q1.dat',dtype='<f4').reshape(5,-1)
        for i,w in enumerate(block):
            p=iter(w)
            def take(*s):return np.asarray([next(p) for _ in range(int(np.prod(s)))]).reshape(s)
            x=np.clip((raw-take(144))*take(144),-6.,6.)
            a=np.maximum(x@take(144,64)+take(64),0)
            b=np.maximum(a@take(64,48)+take(48),0)
            y=b@take(48,3)+take(3)
            self.assertIsNone(next(p,None))
            np.testing.assert_allclose(check[:,3*i:3*i+3],y,atol=3e-6)

    def test_validation(self):
        df=pd.read_csv(OUT/'selection.csv')
        self.assertEqual(analyze.checks(),'q2')
        self.assertEqual(df.loc[df.score.idxmax(),'label'],'s1b2m4')
        np.testing.assert_allclose(df.ddr-.4*df.frames-.018*df.dup100,df.score,atol=2e-7)

    def test_results(self):
        x=pd.concat([read('learned'),read('reference')],ignore_index=True)
        d,k=checked(x,'test',32,analyze.ARMS)
        self.assertEqual(len(d),17920)
        for sample in [x.iloc[1:],pd.concat([x,x[:1]]),x.assign(acked=-1)]:
            with self.assertRaises(AssertionError):checked(sample,'test',32,analyze.ARMS)
        hard=d[d.channel.isin(['p10','p25','switch'])]
        tab=hard.groupby('policy').ok8.mean()/.12
        ci=pd.read_csv(OUT/'paired_hard.csv').query('primary')
        self.assertEqual(len(ci),4)
        for r in ci.itertuples():
            self.assertAlmostEqual(tab[r.subject]-tab[r.reference],r.estimate,places=6)
            self.assertEqual(r.coverage,.9875)

    def test_followup(self):
        x=pd.concat([read('confirm'),read('short')],ignore_index=True)
        d,k=checked(x,'confirm',32,['adaptive','light','fast','q1','short','rapid'])
        self.assertEqual(len(d),7680)
        self.assertTrue((d.budget==1).all())
        hard=d[d.channel.isin(['p10','p25','switch'])]
        tab=hard.groupby('policy').ok8.mean()/.12
        ci=pd.read_csv(OUT/'confirm_intervals.csv').query('metric=="ddr8_pp"')
        self.assertEqual(len(ci),5)
        for r in ci.itertuples():
            self.assertAlmostEqual(tab[r.subject]-tab[r.reference],r.estimate,places=6)
            self.assertEqual(r.coverage,.99)
        self.assertEqual(list(ci.query('lo>0').subject),['short'])
        extra=pd.read_csv(OUT/'confirm_exploratory.csv').query('channel=="asymmetric"')
        self.assertEqual(len(extra),3)
        for r in extra.itertuples():
            self.assertTrue(r.exploratory)
            self.assertAlmostEqual(tab['short']-tab[r.reference],r.estimate,places=6)

    def test_manifest(self):
        for p,h in json.loads((OUT/'manifest.json').read_text())['sha256'].items():
            self.assertEqual(sha(Path(p)),h,p)

if __name__=='__main__':unittest.main()
