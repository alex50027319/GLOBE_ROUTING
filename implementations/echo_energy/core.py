"""Local routing views and post-transmission radio energy accounting."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import numpy as np
from implementations.echo_cdf.policy import (RadioWorld, D, SEEDS, Rule, CDF,
    load_model, evaluate, features, predict, values)
from implementations.onward.rollout import new_rows
from implementations.onward.world import (N, R, HELLO_BYTES, LOCATION_BYTES,
    FRAME_BYTES, ACK_BYTES, norm, rng_for)

OUT = Path('review/EchoEnergy')
PROFILES = [(age,mutual) for age in (1.,1.5,2.) for mutual in (True,False)]
ORIGINAL = (1., True)

def samples(part, stress, n):
    for row in new_rows('rollout_train', n):
        suffix = 'stress' if stress else 'regular'
        key = f'echo-energy-v1|{part}|{suffix}|{row["key128"]}'
        row.update(split=suffix, key128=sha256(key.encode()).hexdigest()[:32],
                   noise=3. if stress else 0.)
        if stress:
            row.update(speed_mps=row['speed_mps']+10, post_tx_pct=row['post_tx_pct']+10)
        losses=(30,40) if stress else (10,25)
        for loss in ([losses[row['replicate']%2]] if part=='train' else losses):
            yield dict(row, hello=loss)

def split_rows(part):
    n={'train':(100,100),'dev':(50,25),'test':(100,50)}[part]
    for stress in (0,1):
        yield from samples(part,stress,n[stress])

def tx_mj(size, distance):
    """First-order radio, bytes and metres in, millijoules out."""
    return 8*size*(50e-6+1e-7*min(R,distance)**2)

def rx_mj(size):
    return 8*size*50e-6

def control_load(w):
    # Recreate precisely the existing HELLO event clock over [0,1) for accounting.
    c=w.cfg
    g=rng_for(w.key,'hello-clock')
    times=-2.5+g.uniform(0,c.period,(1,N))
    steps=g.uniform(.9*c.period,1.1*c.period,(int(4/c.period)+2,N))
    times=np.vstack([times,times+steps.cumsum(0)])
    i,v=np.nonzero((times>=0)&(times<1))
    assert len(i)==w.hello_count
    index=times[i,v]*20+50
    k=index.astype(int)
    p=w.p[k]+(index-k)[:,None,None]*(w.p[k+1]-w.p[k])
    diff=p-p[np.arange(len(v)),v,None,:]
    # In-range receivers listen even to an undecodable HELLO.
    return int((np.sum(diff*diff,axis=2)<=R**2).sum()-len(i))

def control_mj(w,byte):
    size=HELLO_BYTES+byte
    return (w.hello_count*tx_mj(size,R)+w.listeners*rx_mj(size)
            +tx_mj(LOCATION_BYTES,R)+(N-1)*rx_mj(LOCATION_BYTES))

class Meter(RadioWorld):
    """No eligibility check consults physical truth at a remote node."""
    def __init__(self,row):
        super().__init__(row)
        self.profile=ORIGINAL
        self.views={}
        self.listeners=control_load(self)
        self.ctrl=[control_mj(self,i) for i in (0,1)]
        self.events={}
        self.clear()

    def view(self,u,time_ms,kind):
        original=super().view(u,time_ms,kind)
        if self.profile==ORIGINAL:
            return original
        key=(self.profile,u,time_ms,kind)
        if key not in self.views:
            age_limit,mutual=self.profile
            t=time_ms*.001
            table=self.base[u].copy()
            for b in self.rx[u]:
                if b.t>t:break
                table[b.v]=b
            records=[];summaries=[]
            for v,b in sorted(table.items()):
                age=t-b.t
                if age>age_limit or (mutual and u not in b.echo):
                    continue
                pos=b.p+age*b.vel
                if norm(pos-original.p)<=R:
                    records.append((v,age,pos,b.vel,b.encode(kind,self.cfg)))
                    summaries.append(self.received_extra(b))
            self.views[key]=replace(original,records=tuple(records),summaries=tuple(summaries))
        return self.views[key]

    def clear(self):
        self.air=0.
        self.fixed=0.
        self.dist2=0.
        self.retries=0
        self.data_rx=0

    def transmit(self,u,v,start_ms,attempt):
        key=(u,v,start_ms,attempt)
        if key not in self.events:
            status=super().transmit(*key)
            t=(start_ms+5)*.001
            d=norm(self.pos(u,t)-self.pos(v,t))
            ok=int(status=='ok')
            listening=int(status!='range')
            rx=rx_mj(FRAME_BYTES)*listening+ok*rx_mj(ACK_BYTES)
            size=FRAME_BYTES+ok*ACK_BYTES
            self.events[key]=(status,tx_mj(size,d)+rx,tx_mj(size,R)+rx,
                              min(d,R)**2*size,listening)
        status,air,fixed,d2,listen=self.events[key]
        self.air+=air
        self.fixed+=fixed
        self.dist2+=d2
        self.data_rx+=listen
        self.retries+=int(attempt>0)
        return status

    def stamp(self,r,byte):
        assert r['control_bytes']==LOCATION_BYTES+self.hello_count*(HELLO_BYTES+byte)
        r.update(air_mj=self.air,constant_mj=self.fixed,control_mj=self.ctrl[byte],
                 retries=self.retries,hello_count=self.hello_count,hello_rx=self.listeners,
                 byte_m2=self.dist2,rx_frames=self.data_rx)
        return r

def forward(w,ranker,**kw):
    w.clear()
    return w.stamp(evaluate(w,ranker,**kw),int(ranker.byte))

def extra_features(view,seen,actions,state):
    x,s,_=features(view,seen,actions,state,True)
    records={r[0]:(r,i) for r,i in zip(view.records,view.summaries)}
    rows=[]
    for a in actions:
        (_,age,p,v,_),(echo,word)=records[a.node]
        dist=norm(p-view.p)/R
        future=norm(p-view.p+.008*(v-view.vel))/R
        rows.append([view.u in echo,age>1.,dist**2,future,dist>.95,
                     min(1.,max(0.,(future-.90)*10)),float(view.dst in echo and view.u in echo)])
    return np.column_stack([x,np.array(rows,np.float32)]),s

class EnergyRule(Rule):
    def __init__(self,log):
        super().__init__(True)
        self.log=log

    def __call__(self,actions,state):
        if len(actions)==1:return actions[0]
        x,s=extra_features(self.view,self.seen,actions,state)
        self.log.append(x)
        return actions[s.argmax()]

class Tuned(Rule):
    def __init__(self,model,deadline,config,cache):
        super().__init__(True)
        self.model=model
        self.deadline=deadline
        self.config=config
        self.cache=cache

    def __call__(self,actions,state):
        if len(actions)==1:return actions[0]
        name,lam,eta=self.config
        key=(name,self.view.u,self.seen,state,tuple(a.node for a in actions))
        if key not in self.cache:
            x,s=extra_features(self.view,self.seen,actions,state)
            p=predict(self.model,x[:,:84] if name=='old' else x)
            self.cache[key]=(p,s,x[:,86])
        p,s,d2=self.cache[key]
        score=values(p,self.deadline-state[1])+lam*s-eta*d2
        return actions[int(score.argmax())]
