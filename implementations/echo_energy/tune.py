"""Select the local cache, train five heads, then select the forwarding score."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import json
import time
import argparse
import numpy as np
import pandas as pd
from implementations.echo_cdf.train import OUT as PRIOR, train_one
from implementations.echo_cdf.experiment import digest
from .core import (OUT, PROFILES, Meter, D, SEEDS, Rule, EnergyRule, Tuned,
                   load_model, forward, split_rows)

GRID=[('rule',0.,0.),('old',.35,0.)]+[
    ('fit',lam,eta) for lam in (.12,.24,.35,.6) for eta in (0.,.12,.35)]
def stats(r,d=0):
    y=r['delivered']
    on=np.mean([y*(r['elapsed_ms']<=k) for k in D]) if not d else y*(r['elapsed_ms']<=d)
    return (100*on,100*y,r['air_mj']+r['control_mj'],r['air_mj'],r['attempts'])

def cache_probe(row):
    w=Meter(row)
    result=[]
    for j,prof in enumerate(PROFILES):
        w.profile=prof
        result.append((row['split'],j,*stats(forward(w,Rule(True)))))
    return result

def collect(row,profile):
    w=Meter(row)
    w.profile=profile
    trace=[];xs=[]
    original=forward(w,EnergyRule(xs),record=trace)
    assert len(trace)==len(xs)
    samples=[]
    for x,(prefix,actions,state,taken) in zip(xs,trace):
        labels=[]
        for a in actions:
            z=original if a.node==taken else forward(w,Rule(True),force=prefix+(a.node,))
            rem=z['elapsed_ms']-state[1]
            assert rem>0
            labels.append(min(20,(rem-1)//5) if z['delivered'] else 21)
        samples.append((x,labels))
    return samples

def init_models():
    global nets
    nets={(name,s):load_model(folder/'models'/f'cdf_1_{s}.npz')
          for name,folder in [('old',PRIOR),('fit',OUT)] for s in SEEDS}

def score_probe(row,profile):
    w=Meter(row)
    w.profile=profile
    results=[]
    results.append((row['split'],0,*stats(forward(w,Rule(True)))))
    for seed in SEEDS:
        cache={}
        for j,c in enumerate(GRID[1:],1):
            for d in D:
                pi=Tuned(nets[c[0],seed],d,c,cache)
                results.append((row['split'],j,*stats(forward(w,pi),d)))
    return results

def choose(batches,grid,name):
    data=pd.DataFrame([z for batch in batches for z in batch],
                      columns=['split','id','ddr','pdr','total_mj','air_mj','tries'])
    table=data.groupby(['split','id']).mean()
    table['mj_on']=100*table.total_mj/table.ddr
    avg=table.groupby('id').mean()
    top=avg[avg.ddr>=avg.ddr.max()-.15].sort_values(['mj_on','ddr'],ascending=[True,False])
    winner=int(top.index[0])
    out=pd.concat([table.reset_index(),avg.reset_index().assign(split='equal')])
    out['config']=out.id.map(lambda j:str(grid[j]))
    out['selected']=out.id==winner
    out.to_csv(OUT/(name+'.csv'),index=False,float_format='%.9f')
    print(name,grid[winner],avg.round(4).to_string(),flush=True)
    return grid[winner]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=5)
    a=parser.parse_args()
    t=time.monotonic()
    dst=OUT/'models'
    dst.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as pool:
        profile=choose(pool.map(cache_probe,split_rows('dev'),chunksize=12),PROFILES,'cache_dev')
        data=[(x,y,i) for i,batch in enumerate(pool.map(partial(collect,profile=profile),
              split_rows('train'),chunksize=8)) for x,y in batch]
    x=np.vstack([a for a,b,i in data]);y=np.concatenate([b for a,b,i in data])
    g=np.repeat(np.arange(len(data)),[len(b) for a,b,i in data])
    indices=np.asarray([i for a,b,i in data])
    np.savez_compressed(dst/'train_1.npz',x=x,y=y,group=g,index=indices)
    print('training',x.shape,len(indices),round(time.monotonic()-t,1),flush=True)
    with ProcessPoolExecutor(min(3,a.jobs)) as pool:
        history=list(pool.map(train_one,[(dst,1,s) for s in SEEDS]))
    (dst/'training.json').write_text(json.dumps(history,indent=2))
    with ProcessPoolExecutor(a.jobs,initializer=init_models) as pool:
        setting=choose(pool.map(partial(score_probe,profile=profile),split_rows('dev'),chunksize=6),GRID,'score_dev')
    files=[*sorted(dst.glob('cdf*.npz')),*sorted((PRIOR/'models').glob('cdf_1*.npz')),
           Path(__file__).with_name('core.py'),Path(__file__),OUT/'PLAN.md']
    lock=dict(profile=profile,setting=setting,files={p.as_posix() if not p.is_absolute()
        else p.relative_to(Path.cwd()).as_posix():digest(p) for p in files})
    (OUT/'selection.json').write_bytes(json.dumps(lock,indent=2).encode())
    print('locked',round(time.monotonic()-t,1))
if __name__=='__main__':main()
