"""Follow-up only. One-way link failures can consume at most the same three attempts."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import gzip
import json
import time
import numpy as np
import pandas as pd
from .core import (OUT, SEEDS, D, Meter, ORIGINAL, samples, Tuned, CDF, forward, split_rows)
from .evaluate import DirectedMeter, initialize, check
from . import tune

class Redirect(Tuned):
    changes=0

    def on_retry(self,view,choices,seen,current,tried,state):
        heard={rec[0] for rec,(echo,_) in zip(view.records,view.summaries) if view.u in echo}
        if current in heard:
            return current
        remaining=[a for a in choices if a.node not in tried]
        if not remaining:
            return current
        self.observe(view,seen)
        trusted=[a for a in remaining if a.node in heard]
        self.changes+=1
        return self(trusted or remaining,state).node

def run(pair):
    row,block=pair
    w=DirectedMeter(row,block/100.)
    config=json.loads((OUT/'selection.json').read_text())['setting']
    result=[]
    for mode in ('v1','mutual','tuned','redirect'):
        w.profile=ORIGINAL if mode=='v1' else (2.,mode=='mutual')
        for seed in SEEDS:
            cache={}
            for d in D:
                if mode=='v1':
                    rank=CDF(1,tune.nets['old',seed],d,.35,cache)
                else:
                    cls=Redirect if mode=='redirect' else Tuned
                    rank=cls(tune.nets['fit',seed],d,config,cache)
                z=forward(w,rank)
                result.append(dict(**row,block=block,mode=mode,seed=seed,deadline=d,
                   redirects=rank.changes if mode=='redirect' else 0,
                   **{k:z[k] for k in ['elapsed_ms','delivered','attempts','hops','retries',
                   'air_mj','control_mj','terminal_reason','route']}))
    return result

def followup():
    return [r for s in (0,1) for r in samples('followup',s,50)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=5)
    a=p.parse_args()
    check()
    rows=followup()
    assert len({r['key128'] for r in rows})==1600
    assert not ({r['key128'] for r in rows} & {r['key128'] for part in ('train','dev','test') for r in split_rows(part)})
    jobs=[(r,b) for r in rows for b in (0,10,25)]
    t=time.monotonic()
    with ProcessPoolExecutor(a.jobs,initializer=initialize,initargs=(False,)) as pool:
        with gzip.GzipFile(filename=str(OUT/'followup.csv.gz'),mode='wb',mtime=0) as f:
            out=[]
            for j,z in enumerate(pool.map(run,jobs,chunksize=10),1):
                out.extend(z)
                if j%600==0:
                    f.write(pd.DataFrame(out).to_csv(index=False,header=j==600,lineterminator='\n').encode())
                    out.clear()
                    print('followup',j,len(jobs),round(time.monotonic()-t,1),flush=True)
            assert not out
if __name__=='__main__':main()
