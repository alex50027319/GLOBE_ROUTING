"""Data-linked checks for the AsymHop experiments. Run from the checkout root."""
from pathlib import Path
import json
import unittest
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from implementations.flare.prepare import sha,OUT
from implementations.flare.analyze import audit,training,check,read,ALL,SG
from implementations.flare.fit import load,returns,warm
from implementations.flare.profiles import driver,PROFILES,SWEEP,generate

class Checks(unittest.TestCase):
    def test_frozen(self):
        for file in ['manifest.json','transfer.json']:
            for f,h in json.loads((OUT/file).read_text())['sha256'].items():
                self.assertEqual(sha(Path(f)),h,f)
        keys=audit()
        self.assertEqual(len(keys),640)
        self.assertEqual(keys.seed.tolist(),list(range(630000,630640)))

    def test_counterfactuals(self):
        d=load()
        r,m=returns(d)
        self.assertEqual((len(d),int(m.sum())),(11832,34195))
        self.assertTrue((r[m==0]==0).all())
        self.assertEqual(int(pd.read_csv(OUT/'training.csv').flips.sum()),1872)
        for b in np.fromfile(OUT/'models/new.dat',dtype='<f4').reshape(5,-1):
            n,u,v=warm(b)
            self.assertEqual(sum(x.numel() for x in n.parameters()),12547)
        self.assertEqual((OUT/'models/switch.dat').stat().st_size,75576*5)
        sample=d[0:1].copy()
        sample[0,159]=0
        with self.assertRaises(AssertionError):returns(sample)

    def test_integrity(self):
        keys=audit()
        raw=pd.concat([read(s) for s in ['reference','short','proposed']],ignore_index=True)
        extra=pd.concat([read(s) for s in ['switch','matched','native','literature']],ignore_index=True)
        d=check(raw,extra,keys)
        self.assertEqual((len(d),d.sent.sum()),(36480,437760))
        self.assertEqual(len(ALL+SG),18)
        fixed=d[d.channel.isin(['p10','p25'])]
        for policy,timely in dict(learn=11000,fast=10613,fr=10885,evo=9085,evor=10278).items():
            self.assertEqual(fixed[fixed.policy==policy].ok8.sum(),timely)
        with self.assertRaises(AssertionError):check(raw,extra.iloc[1:],keys)

    def test_limits(self):
        df=pd.read_csv(OUT/'paired.csv')
        chosen=df[df.primary]
        self.assertEqual(len(chosen),2)
        self.assertTrue(((chosen.lo>0)&(chosen.coverage==.975)).all())
        control=df.query('channel=="fixed" and ref=="fr" and policy=="learn" and metric=="ddr8"').iloc[0]
        self.assertLess(control.lo,0)
        self.assertGreater(control.hi,0)

    def test_headers_and_mobility(self):
        with TemporaryDirectory() as name:
            folder=Path(name)
            for k,(n,side,v,r,dur,per,sz,first) in {**PROFILES,**SWEEP}.items():
                self.assertTrue(n<=64 and first+149*.8<dur)
                generate(folder,k,num=1)
                driver(folder,k)
                src=(folder/'profile.cc').read_text()
                for token in ['bitmap(b,0)','&31)','word>>5','1u<<v','uint32_t tried','K=12;']:
                    self.assertNotIn(token,src)
                self.assertIn('1ULL<<v',src)
                self.assertIn('N='+str(n)+',',src)
                lines=iter((folder/'0').read_text().splitlines())
                u,w,_=map(int,next(lines).split())
                self.assertTrue(0<=u<w<n)
                for _ in range(n):
                    path=np.array([list(map(float,next(lines).split())) for _ in range(int(next(lines)))])
                    self.assertTrue((path[:,1:]>=0).all() and (path[:,1:]<=side).all())
                    self.assertTrue(path[-1,0]>=dur and path[0,0]==0)
                    diff=np.diff(path,axis=0)
                    self.assertTrue((np.linalg.norm(diff[:,1:],axis=1)/diff[:,0]<=v+1.e-8).all())
                self.assertIsNone(next(lines,None))

    def test_long_runs(self):
        d=pd.read_csv(OUT/'profiles.csv.gz')
        self.assertEqual((len(d),int(d.sent.sum())),(200,30000))
        t=d[(d.profile=='xue')&(d.policy=='mc')]
        self.assertTrue((t.decisions==0).all())
        self.assertTrue((t[[f'h{k}' for k in range(150)]]==1).all().all())
        x=pd.read_csv(OUT/'sweep.csv.gz')
        self.assertEqual(len(x),1280)
        self.assertTrue(x.groupby(['profile','seed']).trace_sha256.nunique().eq(1).all())
        self.assertTrue(x.groupby('profile').seed.nunique().eq(10).all())

if __name__=='__main__':unittest.main()
