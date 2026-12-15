"""Replay original and expanded eligibility for every policy, with energy metering."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd
from implementations.echo_cdf import experiment as old
from implementations.echo_cdf.train import OLD,OUT as PRIOR
from implementations.onward.routing import run_episode
from implementations.onward.world import N, R, FRAME_BYTES, rng_for, norm
from implementations.onward_compare.stop import Stop
from implementations.onward.mechanisms import negative_only
from implementations.onward.rollout import greedy
from . import tune
from .core import (D, SEEDS, OUT, ORIGINAL, Meter, Rule, CDF, Tuned, split_rows,
                   forward, tx_mj, rx_mj)

class DirectedMeter(Meter):
    """Synthetic persistent one-way blocks in addition to per-frame loss."""
    def __init__(self,row,rate):
        self.hello_mask=rng_for(row['key128'],'directed-block').random((N,N))>=rate
        super().__init__(row)

    def transmit(self,u,v,start_ms,attempt):
        if self.hello_mask[u,v]:
            return super().transmit(u,v,start_ms,attempt)
        t=(start_ms+5)*.001
        d=norm(self.pos(u,t)-self.pos(v,t))
        self.air+=tx_mj(FRAME_BYTES,d)+rx_mj(FRAME_BYTES)*int(d<=R)
        self.fixed+=tx_mj(FRAME_BYTES,R)+rx_mj(FRAME_BYTES)*int(d<=R)
        self.dist2+=min(d,R)**2*FRAME_BYTES
        self.data_rx+=int(d<=R)
        self.retries+=int(attempt>0)
        return 'loss' if d<=R else 'range'

def initialize(full):
    global profile,setting
    sel=json.loads((OUT/'selection.json').read_text())
    profile=tuple(sel['profile'])
    setting=tuple(sel['setting'])
    tune.init_models()
    if full:old.init(PRIOR,'test')

def run(item):
    i,row,rate=item
    w=DirectedMeter(row,rate/100) if rate else Meter(row)
    result=[]
    def add(name,r,s=0,d=0):
        result.append(dict(**row,block=rate,view=tag,method=name,seed=s,deadline=d,
            **{k:r[k] for k in ('delivered','elapsed_ms','attempts','hops','terminal_reason',
            'connected_at_injection','backtracks','tx_total_bytes','control_bytes',
            'air_mj','constant_mj','control_mj','retries','hello_count','hello_rx','byte_m2','rx_frames','route')}))
    def baseline(name,kind,ranker,seed=0,d=0):
        w.clear()
        r=run_episode(w,kind,ranker=ranker)
        add(name,w.stamp(r,int(kind!='local_R')),seed,d)
    for tag,pr in [('original',ORIGINAL),('expanded',profile),('mutual',(profile[0],True))]:
        w.profile=pr
        if not rate and tag!='mutual':
            baseline('greedy','local_R',greedy)
            baseline('local','local_R',None)
            baseline('fixed','set1fixed_R',negative_only)
            cache={}
            for j,d in enumerate(D):
                baseline('stop','local_R',Stop('stop',j,cache),d=d)
            for (name,s),net in old.external.items():
                net.reset(s+i)
                baseline(name,old.base(name),old.Adapt(net,name),s)
        if tag!='mutual':
            add('rule',forward(w,Rule(True)))
        for s in SEEDS:
            cache={};tc={}
            for d in D:
                if tag!='mutual':
                    pi=CDF(1,tune.nets['old',s],d,.35,cache)
                    add('v1',forward(w,pi),s,d)
                if setting[0]=='rule':
                    if s==SEEDS[0] and d==D[0]: add('tuned',forward(w,Rule(True)))
                else:
                    pi=Tuned(tune.nets[setting[0],s],d,setting,tc)
                    add('tuned',forward(w,pi),s,d)
    return result

def check():
    doc=json.loads((OUT/'selection.json').read_text())
    for name,h in doc['files'].items():
        if old.digest(Path(name))!=h: raise ValueError('Updated after lock: '+name)
    for name,h in json.loads((OLD/'runtime.json').read_text())['output_sha256'].items():
        if old.digest(OLD/name)!=h:raise ValueError('Changed prior: '+name)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=5)
    parser.add_argument('--directed',action='store_true')
    a=parser.parse_args()
    check()
    t=time.monotonic()
    rows=[(i,row,r) for i,row in enumerate(split_rows('test'))
          if not a.directed or row['replicate']<25 for r in ((10,25) if a.directed else (0,))]
    out=OUT/('directed.csv.gz' if a.directed else 'trials.csv.gz')
    import gzip
    with ProcessPoolExecutor(a.jobs,initializer=initialize,initargs=(not a.directed,)) as pool:
        with gzip.GzipFile(filename=str(out),mode='wb',mtime=0) as z:
            batches=[]
            for j,packet in enumerate(pool.map(run,rows,chunksize=8),1):
                batches.extend(packet)
                if j%400==0 or j==len(rows):
                    df=pd.DataFrame(batches)
                    z.write(df.to_csv(index=False,header=j<=400,lineterminator='\n').encode())
                    batches.clear()
                    print(out.name,j,len(rows),round(time.monotonic()-t,1),flush=True)
    print('SHA256',old.digest(out))
if __name__=='__main__':main()
