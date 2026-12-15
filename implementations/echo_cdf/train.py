"""Offline Monte Carlo policy improvement with simulator action branches."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from implementations.onward.rollout import new_rows
from .policy import RadioWorld,Rule,evaluate,SEEDS

OUT=Path('review/EchoCDF')
OLD=Path('review/Onward_Comparison/a100')

def rows(split,n=None):
    size={'train':200,'dev':50,'test':100,'shift':50}[split] if n is None else n
    for r in new_rows('rollout_train',size):
        if split!='train':
            r.update(split=split,key128=sha256(('echo-cdf-v1|'+split+'|'+r['key128']).encode()).hexdigest()[:32])
        if split=='shift':
            r.update(speed_mps=r['speed_mps']+10,post_tx_pct=r['post_tx_pct']+10,noise=3.)
        for hello in ((10 if r['replicate']%2==0 else 25,) if split=='train' else
                      (30,40) if split=='shift' else (10,25)):
            yield dict(r,hello=hello)

def sample(row):
    w=RadioWorld(row)
    data=[]
    for b in (False,True):
        trace=[]; xs=[]; ys=[]
        ref=evaluate(w,Rule(b,xs),record=trace)
        assert len(trace)==len(xs)
        for prefix,actions,state,taken in trace:
            labels=[]
            for a in actions:
                r=ref if a.node==taken else evaluate(w,Rule(b),force=prefix+(a.node,))
                ms=r['elapsed_ms']-state[1]
                assert ms>0
                labels.append(min(20,(ms-1)//5) if r['delivered'] else 21)
            ys.append(labels)
        data.append((xs,ys))
    return data

def collect(dest,jobs,n=None):
    t=time.monotonic()
    inputs=list(rows('train',n))
    sets=[[],[]]
    with ProcessPoolExecutor(jobs) as pool:
        for i,batches in enumerate(pool.map(sample,inputs,chunksize=8)):
            for b,(xs,ys) in enumerate(batches):
                for x,y in zip(xs,ys):sets[b].append((x,y,i))
            if i%400==399:print('sample',i+1,round(time.monotonic()-t,1),flush=True)
    for b,items in enumerate(sets):
        X=np.vstack([v[0] for v in items])
        Y=np.concatenate([v[1] for v in items])
        group=np.repeat(np.arange(len(items)),[len(v[1]) for v in items])
        index=np.array([v[2] for v in items])
        np.savez_compressed(dest/f'train_{b}.npz',x=X,y=Y,group=group,index=index)
        print(b,len(items),len(Y),flush=True)

def train_one(args):
    folder,b,seed=args
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    t=time.monotonic()
    with np.load(folder/f'train_{b}.npz') as z:
        x=z['x']; y=z['y']
        g=z['group']
    m=x.mean(0);scale=1/x.std(0).clip(.08)
    X=torch.from_numpy(np.clip((x-m)*scale,-6,6))
    Y=torch.tensor(y,dtype=torch.long)
    # Equal state mass rather than over-weighting high-degree relays.
    weights=torch.tensor(1/np.bincount(g)[g],dtype=X.dtype)
    weights/=weights.mean()
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.ReLU(),nn.Linear(64,48),nn.ReLU(),nn.Linear(48,22))
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.001)
    losslog=[]
    for epoch in range(25):
        if epoch==18:opt.param_groups[0]['lr']=.0009
        total=0.
        for ix in torch.randperm(len(X)).split(512):
            pred=model(X[ix])
            loss=nn.functional.cross_entropy(pred,Y[ix],reduction='none')
            cdf=pred.softmax(-1).cumsum(-1)
            true=(torch.arange(22)[None,:]>=Y[ix,None]).float()
            loss=((loss+2*(cdf-true).square().mean(1))*weights[ix]).mean()
            opt.zero_grad();loss.backward();opt.step()
            total+=float(loss.detach())*len(ix)
        losslog.append(total/len(X))
    arrays=[m,scale]
    for layer in (model[0],model[2],model[4]):
        arrays.extend([layer.weight.detach().numpy().T,layer.bias.detach().numpy()])
    from .policy import predict
    np.testing.assert_allclose(predict(arrays,x[:100]),model(X[:100]).softmax(-1).detach().numpy(),rtol=2e-4,atol=2e-6)
    np.savez_compressed(folder/f'cdf_{b}_{seed}.npz',**{f'p{i}':a for i,a in enumerate(arrays)})
    meta=dict(byte=b,seed=seed,samples=len(X),states=int(g[-1]+1),parameters=sum(p.numel() for p in model.parameters()),loss=losslog,torch=str(torch.__version__),seconds=time.monotonic()-t)
    print(b,seed,round(losslog[-1],4),round(meta['seconds'],1),flush=True)
    return meta

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--fit-only',action='store_true')
    a=p.parse_args()
    dest=a.out/'models';dest.mkdir(exist_ok=True,parents=True)
    if not a.fit_only:collect(dest,a.jobs)
    with ProcessPoolExecutor(min(4,a.jobs)) as pool:
        meta=list(pool.map(train_one,[(dest,b,s) for b in (0,1) for s in SEEDS]))
    (dest/'training.json').write_text(json.dumps(meta,indent=2))

if __name__=='__main__':main()
