"""Refit the 5 Echo-RL action models on actual fixed-link counterfactuals."""
from pathlib import Path
import sys
import json
import gzip
import numpy as np
import torch
from torch import nn
from implementations.echo_rl.fit import export
from .prepare import OUT, LEGACY, SEEDS, sha

def archive(base,name):
    src=base/name
    with gzip.GzipFile(str(OUT/(name+'.gz')),'wb',mtime=0) as f:
        f.write(src.read_bytes())

def load():
    blocks=[]
    for k in (2,3):
        with gzip.open(OUT/f'train{k}.bin.gz','rb') as f:
            part=np.frombuffer(f.read(),dtype='<f4').reshape(-1,160)
        assert (part[:,2]==k).all()
        assert ((part[:,0]>=610000+320*(k-2))&(part[:,0]<610000+320*(k-1))).all()
        blocks.append(part)
    return np.concatenate(blocks)

def returns(raw):
    assert np.isfinite(raw).all() and np.isin(raw[:,1],[1,2,3]).all()
    t,n,du=raw[:,147:156].reshape(-1,3,3).transpose(2,0,1)
    mask=(raw[:,159,None].astype(int)&(1<<np.arange(3)))!=0
    assert (mask==(t>=0)).all() and mask[:,0].all() and (mask.sum(1)>=2).all()
    assert (n[mask]>0).all() and (t[mask]<=45).all()
    assert mask[np.arange(len(raw)),raw[:,158].astype(int)].all()
    # Only the loss uses a channel weight. A network never observes the channel label.
    r=1.*((t>0)&(t<=8))+.30*(t>0)-.006*n-.03*du-.003*np.minimum(t,12)
    r[~mask]=0
    return r.astype('f'),mask.astype('f')

def warm(block):
    net=nn.Sequential(nn.Linear(144,64),nn.ReLU(),nn.Linear(64,48),nn.ReLU(),nn.Linear(48,3))
    mean,scale=block[:144],block[144:288]
    pos=288
    with torch.no_grad():
        for layer in (net[0],net[2],net[4]):
            n,m=layer.weight.shape
            layer.weight.copy_(torch.tensor(block[pos:pos+n*m].reshape(m,n).T))
            pos+=n*m
            layer.bias.copy_(torch.tensor(block[pos:pos+n]))
            pos+=n
    assert pos==len(block) and export(net,mean,scale)==block.tobytes()
    return net,mean,scale

def fit(raw):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    old=LEGACY/'models/q1.dat'
    blocks=np.fromfile(old,dtype='<f4').reshape(5,-1)
    r,m=returns(raw)
    R,M=torch.tensor(r),torch.tensor(m)
    w=torch.tensor(np.where(raw[:,1]==3,.35,1.),dtype=torch.float32)
    held=((raw[:,0].astype(int)-610000)//8)%8==7
    train,valid=[torch.tensor(np.flatnonzero(v)) for v in [~held,held]]
    checkpoints=[]
    logs=[]
    for seed,block in zip(SEEDS,blocks):
        torch.manual_seed(seed)
        net,mean,scale=warm(block)
        X=torch.tensor(np.clip((raw[:,3:147]-mean)*scale,-6.,6.))
        opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.002)
        def objective(ix):
            m=M[ix]
            delta=(net(X[ix])-R[ix])*m
            pair=delta-(delta.sum(1,keepdim=True)/m.sum(1,keepdim=True))*m
            per=(pair.square()+.10*delta.square()).sum(1)/m.sum(1)
            return (per*w[ix]).sum()/w[ix].sum()
        best=float('inf')
        for ep in range(16):
            if ep:
                for ix in train[torch.randperm(len(train))].split(256):
                    opt.zero_grad()
                    loss=objective(ix)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),1.)
                    opt.step()
            with torch.no_grad():
                h=float(objective(valid))
                logs.append(dict(seed=seed,epoch=ep,train=float(objective(train)),holdout=h))
                if ep>0 and h<best:
                    best,chosen,saved=h,ep,export(net,mean,scale)
        for row in logs:
            if row['seed']==seed:row['chosen']=row['epoch']==chosen
        checkpoints.append(saved)
        print(seed,chosen,best,flush=True)
    folder=OUT/'models'
    folder.mkdir(exist_ok=True,parents=True)
    target=folder/'new.dat'
    target.write_bytes(b''.join(checkpoints))
    result=dict(samples=len(raw),returns=int(m.sum()),fit=len(train),holdout=len(valid),
        fixed=int((raw[:,1]!=3).sum()),start_sha256=sha(old),end_sha256=sha(target),history=logs)
    (folder/'train.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(len(raw),len(train),len(valid),int(m.sum()))

if __name__=='__main__':
    if len(sys.argv)>1:
        for k in (2,3):
            for ext in ('bin','csv'):archive(Path(sys.argv[1]),f'train{k}.{ext}')
    fit(load())
