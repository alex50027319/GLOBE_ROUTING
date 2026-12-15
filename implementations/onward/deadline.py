"""Exploratory redesign: deadline-specific paired advantage, one paid intervention.

A separate probe. Each packet has a preassigned end-to-end deadline. An action
change uses its entire learned intervention budget; afterwards the deployed
controller is the same fixed one-backtrack rollout policy used for the labels.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from hashlib import sha256
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from . import rollout as rl
from .routing import run_episode
from .world import World,Config
from .experiment import execute,digest,keys
from .mechanisms import Once
D=(25,35,50,100)
ARMS=('local_R','set1_R','one_deviation','deadline_once')

def returns(r):
    # Paired difference of delivery-by-deadline indicators, with common resource penalties.
    return np.array([float(bool(r['delivered']) and r['elapsed_ms']<=d) for d in D]) + (
            .2*r['delivered']-.012*r['attempts']-.02*r['backtracks'])

def collect(row):
    world=World(row)
    trace=[]
    base=run_episode(world,'local_R',record=trace)
    out=[]
    for prefix,actions,state,taken in trace:
        _,others,x=rl.features(actions,state)
        for j,a in enumerate(others):
            y=run_episode(world,'local_R',force=prefix+(a.node,))
            out.append((x[j],returns(y)-returns(base)))
    return out

def fit(x,y,seed):
    gen=np.random.default_rng(seed)
    mean=x.mean(0)
    sd=x.std(0).clip(.1)
    x=((x-mean)/sd).clip(-5,5)
    w=48
    params=[gen.normal(0,np.sqrt(1/x.shape[1]),(x.shape[1],w)),np.zeros(w),
            gen.normal(0,.03,(w,len(D))),np.zeros(len(D))]
    m=[np.zeros_like(a) for a in params]
    s=[np.zeros_like(a) for a in params]
    step=0
    for _ in range(24):
        order=gen.permutation(len(x))
        for k in range(0,len(order),256):
            step+=1
            ix=order[k:k+256]
            a,b,c,d=params
            h=np.tanh(x[ix]@a+b)
            err=(h@c+d-y[ix])/len(ix)
            dh=(err@c.T)*(1-h*h)
            for j,g in enumerate([x[ix].T@dh+.0003*a,dh.sum(0),h.T@err+.0003*c,err.sum(0)]):
                m[j]=.9*m[j]+.1*g
                s[j]=.999*s[j]+.001*g*g
                params[j]-=.003*(m[j]/(1-.9**step))/(np.sqrt(s[j]/(1-.999**step))+1e-8)
    return [mean,sd,*params]

def train(folder,jobs):
    with ProcessPoolExecutor(jobs) as pool:
        all_pairs=[pair for result in pool.map(collect,rl.new_rows('rollout_train',200),chunksize=8) for pair in result]
    x,y=map(np.stack,zip(*all_pairs))
    with np.load(folder/'local_R_pairs.npz') as prev:
        np.testing.assert_allclose(x,prev['x'])
        np.testing.assert_allclose(y[:,-1],prev['y'])
    print('matched original training pairs',len(y),flush=True)
    ws=[fit(x,y,seed) for seed in rl.SEEDS]
    np.savez_compressed(folder/'deadline_critics.npz',**{str(i):np.stack(v) for i,v in enumerate(zip(*ws))})

def init(folder):
    global params
    rl.init_critics(folder/'critics.npz',Config())
    with np.load(folder/'deadline_critics.npz') as data:
        params=[data[str(i)] for i in range(6)]

class Rule:
    def __init__(self,j):
        self.head=j
        self.used=False
    def __call__(self,actions,state):
        ref=max(actions,key=lambda a:a.z)
        if self.used or len(actions)<2 or state[1]>=D[self.head]:
            return ref
        _,others,x=rl.features(actions,state)
        mean,sd,a,b,c,d=params
        h=np.tanh(((x[None,:,:]-mean[:,None,:])/sd[:,None,:]).clip(-5,5)@a+b[:,None,:])
        preds=(h*c[:,None,:,self.head]).sum(-1)+d[:,self.head,None]
        gain=preds.mean(0)-preds.std(0)-rl.MARGIN
        j=int(gain.argmax())
        if gain[j]<=0: return ref
        self.used=True
        return others[j]

def cases():
    used={row['key128'] for s,n in [('rollout_train',200),('rollout_validation',200),('rollout_stress',100)]
          for row in rl.new_rows(s,n)}
    used.update(row['key128'] for s in ('dev','sizing','confirm') for row in keys(s))
    for r in rl.new_rows('rollout_validation',100):
        r['split']='deadline_probe'
        r['key128']=sha256(('head-audit-v1|'+r['key128']).encode()).hexdigest()[:32]
        assert r['key128'] not in used
        used.add(r['key128'])
        yield r

def run(row):
    w=World(row)
    records=[]
    base={'local_R':run_episode(w,'local_R'),'set1_R':run_episode(w,'set1_R'),
          'one_deviation':run_episode(w,'local_R',ranker=Once(rl.critics['local_R']))}
    for j,d in enumerate(D):
        rule=Rule(j)
        result=run_episode(w,'local_R',ranker=rule)
        for arm,entry in {**base,'deadline_once':result}.items():
            r=dict(row,**entry)
            r.update(policy=arm,deadline_ms=d,deadline_met=int(entry['delivered'] and entry['elapsed_ms']<=d),
                     intervened=int(arm=='deadline_once' and rule.used))
            records.append(r)
    return records

def report(folder):
    df=pd.read_csv(folder/'deadline_probe.csv.gz')
    rng=np.random.default_rng(304)
    rows=[]
    for (pop,d),g in df.groupby(['population','deadline_ms']):
        y=g.pivot(index=['generator','speed_mps','post_tx_pct','key128'],columns='policy',values='deadline_met')
        assert len(y)==800 and not y.isna().any().any()
        delta=y.rsub(y.deadline_once,axis=0)
        boots=np.zeros((10000,len(y.columns)))
        for _,a in delta.groupby(level=[0,1,2]):
            assert len(a)==100
            boots+=rng.multinomial(100,np.full(100,.01),size=10000)@a.to_numpy()/8
        lo,hi=np.quantile(boots,[.025,.975],axis=0)
        for i,arm in enumerate(y):
            rows.append(dict(population=pop,deadline=d,policy=arm,ddr=100*y[arm].mean(),
                 bytes=g[g.policy==arm].tx_total_bytes.mean(),relative_gain_new_pp=100*delta[arm].mean(),
                 low_pp=lo[i],high_pp=hi[i],new_wins=(delta[arm]>0).sum(),new_losses=(delta[arm]<0).sum()))
    summary=pd.DataFrame(rows)
    summary.to_csv(folder/'deadline_probe_summary.csv',index=False)
    print(summary.round(4).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=5)
    a=p.parse_args()
    train(a.out,a.jobs)
    execute(list(cases()),run,a.jobs,a.out/'deadline_probe.csv.gz',
        dict(arms=ARMS,deadlines_ms=D,split='deadline_probe',seeds=rl.SEEDS,
             weights_sha256=digest(a.out/'deadline_critics.npz'),previous=digest(a.out/'critics.npz')),
        initializer=init,initargs=(a.out,))
    report(a.out)
