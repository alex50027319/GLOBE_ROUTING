"""Post-hoc controls: null handling, one deviation, and deadline sensitivity."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from . import rollout as rl
from .routing import run_episode
from .world import World,Config
from .experiment import execute,digest
from .policy import score

BONUS=score(0.,1.,1.,1)-score(0.,1.,1.,None)
def negative_only(actions,state):
    return max(actions,key=lambda a:a.z+(BONUS if a.bit is None else 0.))

class Once:
    def __init__(self,net):
        self.net=net
        self.used=False
    def __call__(self,actions,state):
        ref=max(actions,key=lambda a:a.z)
        if self.used: return ref
        a=self.net(actions,state)
        self.used=a.node!=ref.node
        return a

ARMS=['local_R','set1_R','set1_no_missing_penalty','fixed_no_missing_penalty',
      'guard_local','one_deviation','guard_set1','one_set1']
def run(row):
    w=World(row,rl.cfg)
    rows=[]
    for name in ARMS:
        kind='local_R' if name in ('local_R','guard_local','one_deviation') else 'set1_R'
        if name=='fixed_no_missing_penalty': kind='set1fixed_R'
        if name.endswith('penalty'):
            rule=negative_only
        elif name.startswith('guard'):
            rule=rl.critics[kind]
        elif name.startswith('one_'):
            rule=Once(rl.critics[kind])
        else: rule=None
        r=run_episode(w,kind,ranker=rule)
        r['policy']=name
        rows.append(dict(row,**r))
    return rows

def summarize(out):
    df=pd.read_csv(out/'mechanisms.csv.gz')
    prev=pd.read_csv(out/'validate.csv.gz')
    cols=['key128','policy','route','tx_total_bytes','deadline_met']
    ix=['key128','policy']
    common=['local_R','set1_R','guard_local','guard_set1']
    pd.testing.assert_frame_equal(df[df.policy.isin(common)][cols].set_index(ix).sort_index(),
                                  prev[prev.policy.isin(common)][cols].set_index(ix).sort_index())
    rows=[]
    rng=np.random.default_rng(120)
    for p,x in df.groupby('population'):
        indexed=x.pivot(index=['generator','speed_mps','post_tx_pct','key128'],
                        columns='policy',values='delivery_ms')
        for d in (25,35,50,100):
            success=(indexed<=d).astype(int)
            delta=success.sub(success.local_R,axis=0)
            bs=np.zeros((10000,len(success.columns)))
            for _,v in delta.groupby(level=[0,1,2]):
                assert len(v)==200
                bs+=rng.multinomial(200,np.full(200,.005),size=10000)@v.to_numpy()/16
            lo,hi=np.quantile(bs,[.025,.975],axis=0)
            for i,k in enumerate(success.columns):
                rows.append(dict(population=p,deadline_ms=d,policy=k,ddr_pct=success[k].mean()*100,
                            delta_pp=delta[k].mean()*100,lo=lo[i],hi=hi[i],
                            wins=(delta[k]>0).sum(),losses=(delta[k]<0).sum()))
    t=pd.DataFrame(rows)
    t.to_csv(out/'deadline_summary.csv',index=False)
    print(t[(t.deadline_ms==100)|(t.policy.isin(['guard_local','set1_R'])&(t.population=='bottleneck'))].round(4).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=5)
    a=p.parse_args()
    w=a.out/'critics.npz'
    execute(list(rl.new_rows('rollout_validation',200)),run,a.jobs,a.out/'mechanisms.csv.gz',
        dict(arms=ARMS,split='rollout_validation',weight_sha256=digest(w),bonus=BONUS),
        initializer=rl.init_critics,initargs=(w,Config()))
    summarize(a.out)
