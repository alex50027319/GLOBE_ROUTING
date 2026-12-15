"""Only a relay's actual received HELLOs enter its routing decision."""
from pathlib import Path
import numpy as np
from implementations.onward.world import World, Config, R, N, norm, lifetime
from implementations.onward.routing import run_episode

D=(25,35,50,100)
SEEDS=(42,77,123,314,2718)

def pack(hops,via):
    if not (1<=hops<=7 and 0<=via<N):
        raise ValueError('invalid hop count or successor')
    return (hops<<5)|via

def unpack(code):
    if type(code) is not int or not 32<=code<=255 or (code&31)>=N:
        return None
    return code>>5,code&31

class RadioWorld(World):
    """One known sink. 0 means no estimate. The short distance is advice, not a route."""
    def __init__(self,row):
        self.words={}
        super().__init__(row,Config(hello_loss=row['hello']/100,noise_m=row.get('noise',0.)))

    def encode_extra(self,msg,table):
        # Called before this HELLO is broadcast. table is the sender's own cache.
        best=(8,0.,0.,0)
        for v in sorted(msg.echo):
            old=table[v]
            if msg.v not in old.echo: continue
            age=msg.t-old.t
            x=old.p+age*old.vel-msg.p
            dur=lifetime(x,old.vel-msg.vel)
            if dur<self.cfg.tau: continue
            if v==self.dst:
                hops=1
            else:
                prior=unpack(self.words[v,old.t])
                if prior is None or prior[1]==msg.v: continue
                hops=1+prior[0]
                if hops>7:continue
            best=min(best,(hops,-min(dur,1.),age,v))
        self.words[msg.v,msg.t]=0 if best[0]>7 else pack(best[0],best[-1])

    def received_extra(self,b):
        return b.echo,self.words[b.v,b.t]

def features(view,seen,actions,state,with_byte):
    """Permutation-equivariant per-action features; no node, split or topology ID."""
    records={r[0]:(r,info) for r,info in zip(view.records,view.summaries)}
    nodes={a.node for a in actions}
    exits={v:records[v][1][0]-seen for v in nodes}
    counts={}
    for neigh in exits.values():
        for u in neigh:counts[u]=counts.get(u,0)+1
    rows=[];prior=[];geo=[]
    for a in actions:
        (v,age,p,vel,_),(echo,word)=records[a.node]
        f=a.feature
        ahead=exits[v]
        novel=ahead-nodes
        unique=sum(counts[u]==1 for u in novel)
        common=ahead & nodes
        dst=float(view.dst in echo)
        outside=bool(novel)
        # Reachability evidence can be stale. No candidate is masked by a message.
        direct=dst and f[10]*480<=R+3
        code=unpack(word) if with_byte else None
        blocked=code is not None and code[1] in seen
        valid=code is not None and not blocked
        hop=code[0] if valid else 8
        score=a.z + 5.*direct + 1.0*outside - 1.2*(not ahead)
        if with_byte and valid:score+=3.5-.48*hop
        prior.append(score); geo.append(a.z)
        x=p-view.p
        g=view.goal-view.p
        lateral=norm(x-(np.dot(x,g)/max(np.dot(g,g),.01))*g)/R
        future=norm(x+.025*(vel-view.vel))/R
        row=[*f[:4],*f[6:13],a.z/3.,lateral,future,float(direct),dst,
             min(len(echo),12)/12.,min(len(ahead),8)/8.,len(common)/10.,len(novel)/10.,
             min(unique,5)/5.,float(outside),float(not ahead),
             float(f[10]*480<=R),float(hop==1),float(hop==2),float(valid),
             float(blocked),(8.-hop)/7.,score/6.,len(nodes)/12.,state[2]]
        rows.append(row)
    raw=np.asarray(rows,dtype=np.float32)
    sub=raw[:,[0,1,3,9,14,15,17,19,20,21,26,28,29]]
    context=np.r_[sub.mean(0),sub.max(0),sub.min(0)]
    return np.column_stack((raw,sub-sub.max(0),np.broadcast_to(context,(len(raw),len(context))))),np.asarray(prior),np.asarray(geo)

class Rule:
    def __init__(self,byte=False,record=None):
        self.byte=byte
        self.record=record
    def observe(self,view,seen):
        self.view,self.seen=view,seen
    def __call__(self,actions,state):
        if len(actions)==1:return actions[0]
        x,s,_=features(self.view,self.seen,actions,state,self.byte)
        if self.record is not None:self.record.append(x)
        return actions[s.argmax()]

def evaluate(w,rule,**kwargs):
    r=run_episode(w,'local_R',ranker=rule,**kwargs)
    if rule.byte:
        r['control_bytes']+=w.hello_count
        r['tx_total_bytes']+=w.hello_count
    return r

def predict(model,x):
    m,scale,w,b,v,c,h,d=model
    z=np.clip((x-m)*scale,-6,6)
    z=np.maximum(z@w+b,0)
    z=np.maximum(z@v+c,0)
    z=z@h+d
    p=np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)

def values(p,remaining):
    # 20 right-closed 5 ms bins, separate late-delivery and failure mass.
    slots=min(20,max(0,remaining//5))
    return p[:,:slots].sum(axis=1)+.25*(1.-p[:,-1])-.002*(p@np.minimum(np.arange(1,23),20))

def load_model(path):
    with np.load(path,allow_pickle=False) as f:return tuple(f[f'p{i}'] for i in range(8))

class CDF(Rule):
    def __init__(self,byte,model,deadline,weight,cache=None,once=False):
        super().__init__(byte)
        self.model=model
        self.deadline=deadline
        self.weight=weight
        self.cache={} if cache is None else cache
        self.once=once
        self.changes=0
    def __call__(self,actions,state):
        if len(actions)==1:return actions[0]
        k=(self.view.u,self.seen,state,tuple(a.node for a in actions),self.byte)
        if k not in self.cache:
            x,s,_=features(self.view,self.seen,actions,state,self.byte)
            self.cache[k]=(predict(self.model,x),s)
        p,s=self.cache[k]
        best=int(s.argmax())
        if self.once and self.changes:return actions[best]
        q=values(p,self.deadline-state[1])
        # A negative setting denotes the second, anchored validation family.
        # A non-reference hop must also clear a fixed probability margin.
        adjusted=q+abs(self.weight)*s
        if self.weight<0:
            adjusted[best]+=.035
        idx=int(adjusted.argmax())
        self.changes+=int(idx!=best)
        return actions[idx]
