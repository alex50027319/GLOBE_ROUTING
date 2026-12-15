"""Local, synthetic FANET event tape. Geometry is private to the simulator."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from math import sqrt
import numpy as np

from .mobility import make_trace
from .policy import advertise

N, R, SIDE = 24, 150., 480.
HELLO_BYTES = 28 + 1 + 12 + 12 + 2 + 4 + 3  # MAC + id, pos/vel, seq, timestamp, echo
LOCATION_BYTES = N * (28 + 1 + 12 + 12 + 4)  # fixed reliable location service, one flood/s
FRAME_BYTES = 512 + 28 + 3 + 1 + 1 + 1 + 1 + 4 # data, MAC, visited, prev, dest, TTL, flags, id
ACK_BYTES = 14

@dataclass(frozen=True)
class Config:
    period: float = .5
    tau: float = .05
    arq: int = 3
    ttl: int = 16
    deadline_ms: int = 100
    hello_loss: float = .10
    noise_m: float = 0.
    def __post_init__(self):
        if not (.1 <= self.period <= .5 and 0 < self.tau <= 1 and
                self.arq in (1, 3) and 1 <= self.ttl <= 16 and self.deadline_ms>0 and
                0 <= self.hello_loss <= 1 and self.noise_m >= 0):
            raise ValueError("invalid configuration")

def rng_for(key: str, label: str):
    return np.random.default_rng(int.from_bytes(sha256(f'{key}|{label}'.encode()).digest()[:16],'big'))

def norm(a):
    return sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2])

def lifetime(x, w):
    """Constant-velocity exit time in seconds. Return zero if already outside."""
    c = x[0]**2+x[1]**2+x[2]**2-R*R
    if c>0:
        return 0.
    a = w[0]**2+w[1]**2+w[2]**2
    if a<=1e-12:
        return 60.
    b=x[0]*w[0]+x[1]*w[1]+x[2]*w[2]
    return min(60.,max(0.,(sqrt(max(0.,b*b-a*c))-b)/a))

@dataclass
class Beacon:
    """Message before selecting the experimental encoding. Never given to a policy."""
    v: int
    t: float
    p: np.ndarray
    vel: np.ndarray
    echo: frozenset[int]
    links: dict[int,float]
    cache: dict[str, bytes] = field(default_factory=dict)
    def encode(self,kind,cfg):
        if kind not in self.cache:
            self.cache[kind]=advertise(kind,N,self.v,self.links,cfg.tau,cfg.period)
        return self.cache[kind]

@dataclass(frozen=True)
class LocalView:
    time_ms: int
    u: int
    dst: int
    p: np.ndarray
    vel: np.ndarray
    goal: np.ndarray
    # v, age seconds, observed position projected to decision time, speed, packed bytes
    records: tuple
    # Optional received HELLO fields, aligned with records. Empty for legacy policies.
    summaries: tuple = ()

def connected(positions, source, target):
    delta=positions[:,None,:]-positions[None,:,:]
    adj=np.sum(delta*delta,axis=-1)<=R**2
    seen={source}
    stack=[source]
    while stack:
        for i in np.flatnonzero(adj[stack.pop()]):
            if i==target:
                return True
            if int(i) not in seen:
                stack.append(int(i))
                seen.add(int(i))
    return False

class World:
    def __init__(self,row,cfg=Config()):
        self.cfg=cfg
        self.key=row['key128']
        self.loss=float(row['post_tx_pct'])/100
        self.p,self.vel,self.src,self.dst=make_trace(self.key,row['population'],row['generator'],
                                                    float(row['speed_mps']))
        self.src,self.dst=int(self.src),int(self.dst)
        if self.src==self.dst or self.p.shape!=(71,N,3) or self.vel.shape!=self.p.shape:
            raise ValueError('trace contract violation')
        self.initial=connected(self.p[50],self.src,self.dst)
        self.phase=float(rng_for(self.key,'location').uniform())
        self.rx=[[] for _ in range(N)]
        self.base=[{} for _ in range(N)]
        self._views={}
        self._tape()

    def pos(self,v,t):
        h=t*20.+50
        i=int(h)
        return self.p[i,v]+(h-i)*(self.p[i+1,v]-self.p[i,v])

    def _tape(self):
        c=self.cfg
        g=rng_for(self.key,'hello-clock')
        # Continuous phase and independent jitter at each node; 5 periods or more warm-up.
        times=-2.5+g.uniform(0,c.period,(1,N))
        steps=g.uniform(.9*c.period,1.1*c.period,(int(4/c.period)+2,N))
        times=np.vstack([times,times+steps.cumsum(axis=0)])
        idx,vs=np.nonzero(times<1.)
        order=np.argsort(times[idx,vs])
        ts,vs=times[idx[order],vs[order]],vs[order]
        self.hello_count=int(np.sum(ts>=0))
        # Need no receiver states later than the last possible decision (16*18 ms).
        sel=ts<=.30
        ts,vs=ts[sel],vs[sel]
        fi=ts*20+50
        i=fi.astype(int)
        p=self.p[i]+(fi-i)[:,None,None]*(self.p[i+1]-self.p[i])
        origin=p[np.arange(len(vs)),vs,:]
        delta=p-origin[:,None,:]
        received=(np.sum(delta*delta,axis=2)<=R**2) & (
            rng_for(self.key,'hello-rx').random((len(vs),N))>=c.hello_loss)
        received[np.arange(len(vs)),vs]=False
        if hasattr(self, 'hello_mask'):
            received &= self.hello_mask[vs, :]
        observed=origin+rng_for(self.key,'nav-noise').normal(0,c.noise_m,origin.shape)
        cache=[{} for _ in range(N)]
        encode_extra=getattr(self,'encode_extra',None)
        for k,node in enumerate(vs):
            v=int(node)
            t=float(ts[k])
            vel=self.vel[i[k],v]
            echo=frozenset(j for j,b in cache[v].items() if t-b.t<=2*c.period)
            links={}
            if t>=-2*c.period:
                for j in sorted(echo):
                    b=cache[v][j]
                    if v not in b.echo:
                        continue
                    x=b.p+(t-b.t)*b.vel-observed[k]
                    if norm(x)<=R:
                        links[j]=lifetime(x,b.vel-vel)
            msg=Beacon(v,t,observed[k],vel,echo,links)
            if encode_extra is not None:
                encode_extra(msg,cache[v])
            for recv in np.flatnonzero(received[k]):
                u=int(recv)
                cache[u][v]=msg
                if t<=0:
                    self.base[u][v]=msg
                else:
                    self.rx[u].append(msg)

    def view(self,u,time_ms,kind):
        """The selected arm sees no instantaneous adjacency or pre-TX channel state."""
        key=(u,time_ms,kind)
        if key not in self._views:
            t=time_ms*.001
            fix=self.phase if self.phase<=t else self.phase-1
            goal=self.pos(self.dst,fix)+(t-fix)*self.vel[int(fix*20+50),self.dst]
            own=self.pos(u,t)
            table=self.base[u].copy()
            for b in self.rx[u]:
                if b.t>t: break
                table[b.v]=b
            records=[]
            for v,b in sorted(table.items()):
                age=t-b.t
                if age>2*self.cfg.period or u not in b.echo:
                    continue
                pred=b.p+age*b.vel
                if norm(pred-own)<=R:
                    records.append((v,age,pred,b.vel,b.encode(kind,self.cfg)))
            extra=getattr(self,'received_extra',None)
            summaries=tuple(extra(table[v]) for v,*_ in records) if extra else ()
            self._views[key]=LocalView(time_ms,u,self.dst,own,self.vel[int(t*20+50),u],goal,tuple(records),summaries)
        return self._views[key]

    def transmit(self,u,v,start_ms,attempt):
        """Data channel is evaluated only after choosing a receiver."""
        end=(start_ms+5)*.001
        if norm(self.pos(u,end)-self.pos(v,end))>R:
            return 'range'
        tape=f'{self.key}|data|{start_ms}|{u}|{v}|{attempt}'
        uniform=int.from_bytes(sha256(tape.encode()).digest()[:8],'big')/2**64
        return 'loss' if uniform<self.loss else 'ok'

    def control(self,kind):
        size=len(advertise(kind,N,0,{},self.cfg.tau,self.cfg.period))
        return self.hello_count*(HELLO_BYTES+size)+LOCATION_BYTES
