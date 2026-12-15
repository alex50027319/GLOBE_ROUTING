"""Pilot stopping controller. One override, out-of-fold gains and ridge LSMC."""
import argparse
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from .shared import *

def fit(x,y,seed):
    gen=np.random.default_rng(seed)
    mean=x.mean(0)
    sd=x.std(0).clip(.1)
    x=((x-mean)/sd).clip(-5,5)
    w=48
    params=[gen.normal(0,np.sqrt(1/x.shape[1]),(x.shape[1],w)),np.zeros(w),
            gen.normal(0,.03,(w,y.shape[1])),np.zeros(y.shape[1])]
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

def label(row):
    w=World(row)
    trace=[]
    r0=run_episode(w,'local_R',record=trace)
    def outcome(r):
        return np.r_[returns(r),float(r['terminal_reason']=='no_exit')]
    target=outcome(r0)
    samples=[]
    for prefix,actions,state,node in trace:
        ref,alts,x,c=batch_features(actions,state)
        assert ref.node==node
        delta=np.stack([outcome(run_episode(w,'local_R',force=prefix+(a.node,)))-target for a in alts])
        samples.append((x,delta,c,state[0],state[1]))
    return samples

def predict(par,x):
    m,s,a,b,c,d=par
    return np.tanh(((x-m)/s).clip(-5,5)@a+b)@c+d

def train(path,n,jobs):
    rows=training(n)
    # Never split actions from one episode across folds.
    xs=[]; ys=[]; cs=[]; steps=[]; clocks=[]; episodes=[]; starts=[]
    total=0
    with ProcessPoolExecutor(jobs) as pool:
        for i,items in enumerate(pool.map(label,rows,chunksize=12)):
            for x,y,c,step,clock in items:
                starts.append(total)
                xs.append(x); ys.append(y); cs.append(c)
                episodes.append(i); steps.append(step); clocks.append(clock)
                total+=len(x)
            if i%800==799: print('branch training',i+1,flush=True)
    x=np.concatenate(xs); y=np.concatenate(ys); cs=np.stack(cs)
    episodes=np.array(episodes); steps=np.array(steps); clocks=np.array(clocks)
    folds=np.arange(len(rows))%5
    np.random.default_rng(1708).shuffle(folds)
    groups=np.repeat(folds[episodes],np.diff(starts+[total]))
    oof=np.empty_like(y); out={}
    for j,seed in enumerate(SEEDS):
        par=fit(x[groups!=j],y[groups!=j],seed)
        oof[groups==j]=predict(par,x[groups==j])
        for t,v in enumerate(par): out[f'm{j}_{t}']=v
    # One independently scored action per state, per head. Estimate realized
    # future gains by backward least-squares Monte Carlo on reference paths.
    gain=[]; realized=[]
    for l,r in zip(starts,starts[1:]+[total]):
        best=l+oof[l:r,:4].argmax(axis=0)
        gain.append(oof[best,np.arange(4)])
        realized.append(y[best,np.arange(4)])
    gain=np.array(gain); realized=np.array(realized)
    future=np.zeros((len(rows),4))
    coeff=np.zeros((16,cs.shape[1],4))
    for t in reversed(range(16)):
        ix=np.flatnonzero(steps==t)
        if not len(ix): continue
        v=cs[ix]; ids=episodes[ix]
        assert len(set(ids))==len(ids)
        b=np.linalg.solve(v.T@v+5*np.eye(v.shape[1]),v.T@future[ids])
        coeff[t]=b
        take=(gain[ix]>.02+np.maximum(v@b,0)) & (clocks[ix,None]<np.array(D))
        future[ids]=np.where(take,realized[ix],future[ids])
    out.update(coeff=coeff,actions=total,decisions=len(cs),n=n)
    np.savez_compressed(path,**out)
    print('stopping model',total,'pairs',len(cs),'choice points',flush=True)

def load(path):
    global nets,coeff
    with np.load(path) as data:
        nets=[[data[f'm{j}_{t}'] for t in range(6)] for j in range(5)]
        coeff=data['coeff']

def score_view(actions,state):
    ref,alts,x,c=batch_features(actions,state)
    pred=np.array([predict(p,x) for p in nets])
    mean=pred.mean(0); sd=pred.std(0)
    return ref,alts,mean[:,:4]-sd[:,:4]-.02,mean[:,4]+sd[:,4],np.maximum(c@coeff[state[0]],0)

class Stop:
    def __init__(self,arm,head,cache):
        self.arm=arm; self.head=head; self.cache=cache; self.used=False
    def __call__(self,actions,state):
        if self.used or len(actions)<2 or state[1]>=D[self.head]:
            return max(actions,key=lambda a:a.z)
        # Before intervention all policies see exactly the same baseline prefix.
        key=(state,tuple(actions))
        if key not in self.cache: self.cache[key]=score_view(actions,state)
        ref,alts,adv,risk,cont=self.cache[key]
        v=adv[:,self.head].copy()
        if self.arm in ('risk','both'): v[risk>.02]=-np.inf
        cost=cont[self.head] if self.arm in ('stop','both') else 0.
        j=int(v.argmax())
        if v[j]<=cost: return ref
        self.used=True
        return alts[j]

def evaluate(row):
    w=simulate(row); rows=[]; cache={}
    for name,base,rank in [('local','local_R',None),('greedy','local_R',rl.greedy),
                           ('fixed','set1fixed_R',negative_only)]:
        rows.append(result(row,name,0,run_episode(w,base,ranker=rank)))
    for head,d in enumerate(D):
        for name in ('first','risk','stop','both'):
            policy=Stop(name,head,cache)
            r=run_episode(w,'local_R',ranker=policy)
            rows.append(result(row,name,0,r,int(policy.used),d))
    return rows

def main(out,n,m,jobs):
    import pandas as pd
    out.mkdir(exist_ok=True,parents=True)
    weights=out/'stopping.npz'
    train(weights,n,jobs)
    with ProcessPoolExecutor(jobs,initializer=load,initargs=(weights,)) as pool:
        rows=[r for batch in pool.map(evaluate,testing(m),chunksize=10) for r in batch]
    pd.DataFrame(rows).to_csv(out/'rules.csv.gz',index=False)
    print('rules',len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('--train',type=int,default=200)
    p.add_argument('--test',type=int,default=100);p.add_argument('--jobs',type=int,default=5)
    a=p.parse_args(); main(a.out,a.train,a.test,a.jobs)
