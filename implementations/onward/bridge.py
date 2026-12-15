"""Exploratory falsification on fresh mobile-bridge keys with 25% HELLO loss.

Compare one intervention to two 0-byte controls, a fixed byte, and the same
network using the wrong (100 ms) head. Pair the 25 and 50 ms outcomes by key.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd
from . import deadline as dl, rollout as rl
from .experiment import digest, execute, keys
from .mechanisms import Once, negative_only
from .routing import run_episode
from .world import World, Config

ARMS=('local_R','fresh','fixed_byte','masked100','omit_bridge','mixed')
HEADS=(0,2)
N=500

def train(folder,jobs):
    rows=list(rl.new_rows('rollout_train',200))
    with ProcessPoolExecutor(jobs) as pool:
        data=[(x,y,r['key128']) for r,b in zip(rows,pool.map(dl.collect,rows,chunksize=8))
              for x,y in b]
    x,y,k=map(np.stack,zip(*data))
    with np.load(folder/'local_R_pairs.npz') as z:
        np.testing.assert_array_equal(k,z['key128'])
        np.testing.assert_allclose(x,z['x'])
        np.testing.assert_allclose(y[:,-1],z['y'])
    sets={'omit_bridge':{r['key128'] for r in rows if (r['population'],r['generator'])!=('bottleneck','B')},
          'mixed':{r['key128'] for r in rows if r['replicate']<150}}
    groups={p:np.flatnonzero(np.isin(k,list(ids))) for p,ids in sets.items()}
    budget=min(map(len,groups.values()))
    out={}
    for name,ix in groups.items():
        assert len(sets[name])==2400
        ix=np.sort(np.random.default_rng(27038).choice(ix,budget,replace=False))
        ws=[dl.fit(x[ix],y[ix],s) for s in rl.SEEDS]
        for i,v in enumerate(zip(*ws)):
            out[name+str(i)]=np.stack(v)
        out[name+'_indices']=ix
    np.savez_compressed(folder/'bridge.npz',**out)
    return budget

def init(path):
    global models
    with np.load(path) as z:
        models={name:[z[name+str(i)] for i in range(6)] for name in ('omit_bridge','mixed')}

def fresh(actions,state):
    best=max(a.z for a in actions)
    return min((a for a in actions if best-a.z<=.50),key=lambda a:a.feature[3])

def evaluate(row):
    world=World(row,Config(hello_loss=.25))
    static={'local_R':run_episode(world,'local_R'),
            'fresh':run_episode(world,'local_R',ranker=Once(fresh)),
            'fixed_byte':run_episode(world,'set1fixed_R',ranker=negative_only)}
    records=[]
    for j in HEADS:
        d=dl.D[j]
        results=static.copy()
        for name in ('masked100','omit_bridge','mixed'):
            dl.params=models['mixed' if name=='mixed' else 'omit_bridge']
            rule=dl.Rule(3 if name=='masked100' else j)
            # Common stopping rule isolates the effect of choosing an output head.
            def gated(actions,state):
                return rule(actions,state) if state[1]<d else max(actions,key=lambda a:a.z)
            results[name]=run_episode(world,'local_R',ranker=gated)
        for name,episode in results.items():
            r=dict(row,**episode)
            r.update(policy=name,deadline_ms=d,deadline_met=int(r['delivered'] and r['elapsed_ms']<=d))
            records.append(r)
    return records

def cases():
    seen={r['key128'] for s in ('dev','sizing','confirm') for r in keys(s)}
    seen.update(r['key128'] for s,n in [('rollout_train',200),('rollout_validation',200),('rollout_stress',100)]
                             for r in rl.new_rows(s,n))
    seen.update(r['key128'] for r in dl.cases())
    for r in rl.new_rows('rollout_validation',N):
        if (r['population'],r['generator'])!=('bottleneck','B'): continue
        r['split']='bridge_loss'
        r['key128']=sha256(('bridge-loss-v1|'+r['key128']).encode()).hexdigest()[:32]
        assert r['key128'] not in seen
        seen.add(r['key128'])
        yield r

def summarize(folder):
    df=pd.read_csv(folder/'bridge.csv.gz')
    assert not df.duplicated(['key128','deadline_ms','policy']).any()
    assert len(df)==4*N*len(ARMS)*2 and set(df.policy)==set(ARMS)
    rng=np.random.default_rng(74123)
    rows=[]
    for label,sub in [('paired',df),('25',df[df.deadline_ms==25]),('50',df[df.deadline_ms==50])]:
        wide=sub.pivot_table(index=['speed_mps','post_tx_pct','key128'],columns='policy',values='deadline_met')
        assert len(wide)==4*N and not wide.isna().any().any()
        delta=wide.rsub(wide.omit_bridge,axis=0)
        bs=np.zeros((20000,len(wide.columns)))
        for _,a in delta.groupby(level=[0,1]):
            assert len(a)==N
            bs+=rng.multinomial(N,np.full(N,1/N),size=len(bs))@a.to_numpy()*(100/(4*N))
        # Joint coverage target for five contrasts of the paired endpoint only.
        alpha=.025/(len(ARMS)-1) if label=='paired' else .025
        lo,hi=np.quantile(bs,[alpha,1-alpha],axis=0)
        for i,name in enumerate(wide):
            rows.append(dict(deadline=label,policy=name,ddr_pct=100*wide[name].mean(),
                 omit_minus_policy_pp=100*delta[name].mean(),low_pp=lo[i],high_pp=hi[i],
                 mean_bytes=sub.loc[sub.policy==name,'tx_total_bytes'].mean()))
    result=pd.DataFrame(rows)
    result.to_csv(folder/'bridge_summary.csv',index=False)
    print(result.round(3).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=5)
    a=p.parse_args()
    budget=train(a.out,a.jobs)
    path=a.out/'bridge.npz'
    execute(list(cases()),evaluate,a.jobs,a.out/'bridge.csv.gz',
            dict(split='bridge_loss',arms=ARMS,hello_loss=.25,deadlines=[25,50],
                 worlds_train=2400,samples=budget,seeds=rl.SEEDS,weight_sha256=digest(path)),
            initializer=init,initargs=(path,))
    summarize(a.out)
