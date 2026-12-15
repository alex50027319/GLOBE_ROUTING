"""Counterfactual Monte Carlo policy iteration on paired ns-3 rollouts."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .prepare import SEEDS, OUT, sha

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def data(raw):
    assert raw.ndim==2 and raw.shape[1]==160 and np.isfinite(raw).all()
    x=raw[:,3:147].copy()
    assert (raw[:,0]>=510000).all() and (raw[:,0]<510768).all()
    t,n,dup=raw[:,147:156].reshape(-1,3,3).transpose(2,0,1)
    m=(raw[:,159,None].astype(int)&(1<<np.arange(3)))!=0
    assert (m==(t>=0)).all() and m[:,0].all() and (m.sum(1)>=2).all()
    assert np.all((t[m]>=0)&(t[m]<=45)) and (n[m]>=1).all()
    assert m[np.arange(len(x)),raw[:,158].astype(int)].all()
    # One reward for the entire packet, including concurrent branches and wasted attempts.
    r=1.*((t>0)&(t<=8))+.18*(t>0)-.004*n-.018*dup-.002*np.minimum(t,12)
    r[~m]=0
    return x,r.astype('f'),m.astype('f')

def load_raw(part):
    with gzip.open(OUT/(part+'.bin.gz'),'rb') as f:
        return np.frombuffer(f.read(),dtype='<f4').reshape(-1,160)

def net_init(seed,x):
    # Warm start the original Echo-CDF encoder. The new action head is not a time histogram.
    torch.manual_seed(seed)
    net=nn.Sequential(nn.Linear(144,64),nn.ReLU(),nn.Linear(64,48),nn.ReLU(),nn.Linear(48,3))
    mean=x.mean(0)
    scale=1/np.maximum(x.std(0),.09)
    path=Path('review/EchoEnergy/models')/f'cdf_1_{seed}.npz'
    with np.load(path) as f,torch.no_grad():
        mean[:91]=f['p0'];scale[:91]=f['p1']
        for layer,k in [(net[0],2),(net[2],4)]:
            mat=torch.from_numpy(f[f'p{k}'].T)
            layer.weight[:,:mat.size(1)]=mat
            layer.bias.copy_(torch.from_numpy(f[f'p{k+1}']))
        net[4].weight.normal_(0,.012);net[4].bias.fill_(.3)
    return net,mean,scale

def export(net,mean,scale):
    params=[mean,scale]
    for layer in (net[0],net[2],net[4]):
        params.extend([layer.weight.detach().numpy().T,layer.bias.detach().numpy()])
    return b''.join(p.astype('<f4').tobytes() for p in params)

def fit(raw,iteration):
    x,r,m=data(raw)
    # Never use external dev or test keys to update a model.
    hold=(raw[:,0].astype(int)//8)%8==7
    valid=np.flatnonzero(hold); train=np.flatnonzero(~hold)
    R=torch.tensor(r); M=torch.tensor(m)
    summaries=[]
    folder=OUT/'models'
    folder.mkdir(parents=True,exist_ok=True)
    checkpoints=[]
    for seed in SEEDS:
        net,mean,scale=net_init(seed,x[train])
        X=torch.tensor(np.clip((x-mean)*scale,-6.,6.))
        opt=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.002)
        def objective(idx):
            pred=net(X[idx]);mask=M[idx]
            delta=(pred-R[idx])*mask
            err=delta-(delta.sum(1,keepdim=True)/mask.sum(1,keepdim=True))*mask
            # Exact paired differences at a single decision share the same continuation policy.
            return ((err.square()+.12*delta.square()).sum(1)/mask.sum(1)).mean()
        def assess(epoch):
            with torch.no_grad():
                vals=net(X[valid]);masked=vals.masked_fill(M[valid]==0,-1e6)
                ids=masked.argmax(1)
                gain=R[valid,ids]-R[valid,raw[valid,158].astype(int)]
                return dict(seed=seed,epoch=epoch,train=float(objective(train)),holdout=float(objective(valid)),
                            paired_return_gain=float(gain.mean()))
        summaries.append(assess(0))
        for epoch in range(1,21):
            net.train()
            for idx in torch.tensor(train)[torch.randperm(len(train))].split(384):
                loss=objective(idx)
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
            net.eval()
            summaries.append(assess(epoch))
            if epoch==1 or summaries[-1]['holdout']<best:
                best=summaries[-1]['holdout']
                chosen=export(net,mean,scale);best_epoch=epoch
        for row in summaries:
            if row['seed']==seed:row['chosen']=row['epoch']==best_epoch
        checkpoints.append(chosen)
        print('stage',iteration,'seed',seed,'chosen epoch',best_epoch,'loss',round(best,6),flush=True)
    target=folder/f'q{iteration}.dat'
    target.write_bytes(b''.join(checkpoints))
    result=dict(samples=len(raw),available_actions=int(m.sum()),fit=len(train),holdout=len(valid),
                fit_keys=len(set(raw[train,0])),holdout_keys=len(set(raw[valid,0])),
                sha256=sha(target),history=summaries)
    (folder/f'train{iteration}.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('iteration',type=int,choices=[1,2])
    ap.add_argument('--source',type=Path)
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    tag=f'round{args.iteration}'
    if args.source:
        for ext in ['csv','bin']:
            with gzip.GzipFile(str(OUT/f'{tag}.{ext}.gz'),'wb',mtime=0) as dst:
                dst.write((args.source/f'{tag}.{ext}').read_bytes())
    raw=load_raw(tag)
    if args.iteration==2:
        # Replay first pass to retain coverage of rare bottleneck decisions.
        raw=np.concatenate([load_raw('round1'),raw])
    fit(raw,args.iteration)
if __name__=='__main__':main()
