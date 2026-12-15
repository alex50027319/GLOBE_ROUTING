"""One step of approximate policy iteration with paired simulated rollouts.

No action labels from the topology, no online access to rollouts. Models score
an alternative against a fixed, recovery-enabled reference action. Designed
for offline CPU prototyping, separate from the prespecified 8-arm analysis.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import itertools
import json
import time
import numpy as np
from .world import World, Config
from .routing import run_episode
from .experiment import keys, provenance, execute, digest

SEEDS=(42,77,123,314,2718)
BASES=('local_R','set1_R')
MODES=('greedy','local_R','set1_R','mc_local','mc_set1','guard_local','guard_set1')
MARGIN=.02

def new_rows(split,per_cell):
    if split not in ('rollout_train','rollout_validation','rollout_stress'):
        raise ValueError(split)
    axes=itertools.product(('bottleneck','ordinary'),'AB',(10,30),(0,15),range(per_cell))
    for pop,g,sp,loss,i in axes:
        raw=f'onward-improvement-v1|{split}|{pop}|{g}|{sp}|{loss}|{i}'
        yield dict(split=split,population=pop,generator=g,speed_mps=sp,post_tx_pct=loss,
                   replicate=i,key128=sha256(raw.encode()).hexdigest()[:32])

def utility(r):
    return r['deadline_met']+.2*r['delivered']-.012*r['attempts']-.02*r['backtracks']

def features(actions,state):
    """Permutation-equivariant shared pair features with a pooled local set."""
    ref=max(actions,key=lambda a:a.z)
    others=[a for a in actions if a.node!=ref.node]
    f=np.array([a.feature for a in actions])
    context=np.r_[len(actions)/10,state[2],f[:,[0,1,3,4,5,6]].mean(0),
                  f[:,[0,1,3,4,5,6]].max(0)]
    return ref,others,np.array([np.concatenate((a.feature, ref.feature,
                    np.subtract(a.feature,ref.feature),[a.z-ref.z],context)) for a in others])

def samples(row):
    world=World(row)
    result=[]
    for policy in BASES:
        record=[]
        baseline=run_episode(world,policy,record=record)
        initial=utility(baseline)
        for prefix,actions,state,a in record:
            ref,others,x=features(actions,state)
            assert ref.node==a
            for j,other in enumerate(others):
                r=run_episode(world,policy,force=prefix+(other.node,))
                result.append((policy,x[j],utility(r)-initial,row['key128']))
    return result

def fit(x,y,seed,epochs=24):
    """Shared small critic. Adam on squared Monte Carlo return differences."""
    gen=np.random.default_rng(seed)
    mean=x.mean(0)
    sd=x.std(0).clip(.1)
    x=np.clip((x-mean)/sd,-5,5)
    width=48
    params=[gen.normal(0,np.sqrt(1/x.shape[1]),(x.shape[1],width)),np.zeros(width),
            gen.normal(0,.03,width),np.zeros(1)]
    m=[np.zeros_like(w) for w in params]
    s=[np.zeros_like(w) for w in params]
    step=0
    for epoch in range(epochs):
        order=gen.permutation(len(y))
        for k in range(0,len(y),256):
            ix=order[k:k+256]
            z=x[ix]
            a,b,c,d=params
            h=np.tanh(z@a+b)
            err=(h@c+d-y[ix])/len(ix)
            dh=(1-h*h)*err[:,None]*c
            grads=[z.T@dh+.0003*a,dh.sum(0),h.T@err+.0003*c,np.array([err.sum()])]
            step+=1
            for j,g in enumerate(grads):
                m[j]=.9*m[j]+.1*g
                s[j]=.999*s[j]+.001*g*g
                params[j]-=.003*(m[j]/(1-.9**step))/(np.sqrt(s[j]/(1-.999**step))+1e-8)
    return [mean,sd,*params]

def train(out,per_cell,jobs):
    out.mkdir(parents=True,exist_ok=True)
    rows=list(new_rows('rollout_train',per_cell))
    ids={r['key128'] for r in rows}
    held={r['key128'] for s in ('dev','sizing','confirm') for r in keys(s)}
    assert len(ids)==len(rows) and not ids & held
    data={p:[] for p in BASES}
    t=time.perf_counter()
    meta=provenance()
    with ProcessPoolExecutor(jobs) as pool:
        for i,group in enumerate(pool.map(samples,rows,chunksize=8)):
            for p,x,y,k in group: data[p].append((x,y,k))
            if (i+1)%800==0: print('training worlds',i+1,flush=True)
    payload={}
    for p in BASES:
        x,y,idx=zip(*data[p])
        x,y=np.stack(x),np.array(y)
        np.savez_compressed(out/f'{p}_pairs.npz',x=x,y=y,key128=np.array(idx))
        weights=[fit(x,y,s) for s in SEEDS]
        for j,par in enumerate(zip(*weights)): payload[p+str(j)]=np.stack(par)
        meta[p]=dict(samples=len(y),worlds=len(set(idx)),win=float(np.mean(y>.1)),
                     lose=float(np.mean(y<-.1)),mean_delta=float(y.mean()))
    np.savez_compressed(out/'critics.npz',**payload)
    meta.update(seconds=round(time.perf_counter()-t,2),seeds=SEEDS,per_cell=per_cell,
                nworlds=len(rows),critic_sha256=digest(out/'critics.npz'))
    (out/'training.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print({k:meta[k] for k in (*BASES,'seconds')})

class Critic:
    def __init__(self,params):
        self.params=params
        self.count=0
        self.changes=0
        self.guard=True
    def __call__(self,actions,state):
        if len(actions)<2: return actions[0]
        ref,others,x=features(actions,state)
        mean,sd,a,b,c,d=self.params
        z=np.clip((x[None,:,:]-mean[:,None,:])/sd[:,None,:],-5,5)
        h=np.tanh(z@a+b[:,None,:])
        pred=(h*c[:,None,:]).sum(-1)+d
        gain=pred.mean(0)
        if self.guard: gain=gain-pred.std(0)-MARGIN
        self.count+=1
        best=int(gain.argmax())
        if gain[best]<=0: return ref
        self.changes+=1
        return others[best]

def greedy(actions,state):
    return max(actions,key=lambda a:a.feature[0])

def init_critics(path,config):
    global critics, cfg
    cfg=config
    with np.load(path,allow_pickle=False) as ws:
        critics={p:Critic([ws[p+str(k)] for k in range(6)]) for p in BASES}

def evaluate(row):
    world=World(row,cfg)
    results=[]
    for mode in MODES:
        base='set1_R' if 'set1' in mode else 'local_R'
        model=critics[base]
        model.count=model.changes=0
        model.guard=mode.startswith('guard')
        rule=greedy if mode=='greedy' else (None if mode in BASES else model)
        r=run_episode(world,base,ranker=rule)
        r.update(policy=mode,compared=model.count,switches=model.changes)
        results.append(dict(row,**r))
    return results

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('train','validate','stress'),required=True)
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--per-cell',type=int,default=200)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='train': return train(a.out,a.per_cell,a.jobs)
    scenario='rollout_validation' if a.mode=='validate' else 'rollout_stress'
    rows=list(new_rows(scenario,a.per_cell))
    config=Config() if a.mode=='validate' else Config(noise_m=4.,hello_loss=.25,arq=1)
    weights=a.out/'critics.npz'
    from dataclasses import asdict
    execute(rows,evaluate,a.jobs,a.out/(a.mode+'.csv.gz'),
            dict(split=scenario,arms=MODES,weight_sha256=digest(weights),
                 margin=MARGIN,**asdict(config)),initializer=init_critics,initargs=(weights,config))
if __name__=='__main__':
    main()
