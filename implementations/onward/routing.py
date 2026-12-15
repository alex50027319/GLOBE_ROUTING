"""Common forwarding, retry, loop and paid one-step recovery semantics."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .world import World, LocalView, Config, R, SIDE, ACK_BYTES, FRAME_BYTES, N, lifetime, norm
from .policy import decode_bit, score

ARMS=('local','local_R','set1','set1_R','two_R','degree_R','set2_R','top2_R')

@dataclass(frozen=True)
class Candidate:
    node: int
    z: float
    bit: int|None
    feature: tuple

def candidates(view:LocalView,kind:str,visited:frozenset,prev:int|None,cfg:Config):
    """Only packet metadata and records actually received by this node are available."""
    actions=[]
    goal=view.goal-view.p
    d=norm(goal)
    for v,age,pos,vel,msg in view.records:
        if v in visited: continue
        x=pos-view.p
        rel=vel-view.vel
        distance=norm(x)
        remaining=norm(goal-x)
        let=lifetime(x,rel)
        margin=max(0.,1-distance/R)
        life=min(let/(5*cfg.tau),1.)
        progress=(d-remaining)/SIDE
        bit=decode_bit(kind,N,v,msg,view.u,prev,visited,age,cfg.tau,cfg.period)
        z=score(progress,margin,life,bit)
        feat=(progress*SIDE/R,margin,life,age/(2*cfg.period),float(bit==1),
              float(bit==0),min(let/2,1.),float(np.dot(x,rel))/(max(distance,1.)*60),
              norm(rel)/60,d/SIDE,remaining/SIDE,len(visited)/cfg.ttl,
              min(view.time_ms/cfg.deadline_ms,2.),float(distance<R*.8))
        actions.append(Candidate(v,float(z),bit,feat))
    return actions

def choose(actions,ranker,state):
    if ranker is None:
        return max(actions,key=lambda a:a.z)
    return ranker(actions,state)

def run_episode(w:World,policy:str,ranker=None,record=None,force=()):
    """A ranker sees only legitimate features. force and record allow training rollouts."""
    recovery=policy.endswith('_R')
    kind=policy.removesuffix('_R')
    cfg=w.cfg
    u=w.src
    prev=None
    visited={u}
    route=[u]
    attempt_count=used=elapsed=successful=backtracks=decisions=0
    pending=negatives=unknown=chosen_unknown=0
    reason='ttl'
    for step in range(cfg.ttl):
        view=w.view(u,elapsed,kind)
        choices=candidates(view,kind,frozenset(visited),prev,cfg)
        pending+=len(choices)
        negatives+=sum(c.bit==0 for c in choices)
        unknown+=sum(c.bit is None for c in choices)
        direct=next((c for c in choices if c.node==w.dst),None)
        if not choices:
            if not recovery or backtracks or prev is None or not any(v==prev for v,*_ in view.records):
                reason='no_exit'
                break
            v=prev
            backtracks+=1
        elif direct is not None:
            v=direct.node
        else:
            # Deterministic tie-breaker paired across arms.
            choices.sort(key=lambda a:sha256(f'{w.key}|{elapsed}|{u}|{a.node}'.encode()).digest())
            state=(step,elapsed,backtracks)
            if step<len(force):
                a=next(a for a in choices if a.node==force[step])
            else:
                if hasattr(ranker,'observe'):
                    ranker.observe(view,frozenset(visited))
                a=choose(choices,ranker,state)
            chosen_unknown+=int(a.bit is None)
            v=a.node
            decisions+=1
            if record is not None and len(choices)>1:
                record.append((tuple(route[1:]),choices,state,v))
        if step<len(force) and force[step]!=v:
            raise AssertionError('inconsistent forced prefix')
        retry=getattr(ranker,'on_retry',None)
        tried=set()
        for attempt in range(cfg.arq):
            if attempt:
                elapsed+=attempt
                if retry is not None and v not in visited:
                    v=retry(view,choices,frozenset(visited),v,frozenset(tried),
                            (step,elapsed,backtracks))
                    if not any(c.node==v for c in choices):
                        raise ValueError("invalid retry candidate")
            tried.add(v)
            status=w.transmit(u,v,elapsed,attempt)
            elapsed+=5
            used+=FRAME_BYTES
            attempt_count+=1
            if status=='ok':
                successful+=1
                used+=ACK_BYTES
                break
        if status!='ok':
            reason=status
            break
        prev,u=u,v
        route.append(u)
        visited.add(u)  # retains dead-end vertex as a packet-level blacklist
        if u==w.dst:
            reason='delivered'
            break
    y=int(reason=='delivered')
    ctrl=w.control(kind)
    return dict(policy=policy,connected_at_injection=int(w.initial),delivered=y,
                deadline_met=int(y and elapsed<=cfg.deadline_ms),delivery_ms=elapsed if y else '',
                elapsed_ms=elapsed,tx_total_bytes=used+ctrl,control_bytes=ctrl,
                data_and_ack_bytes=used,attempts=attempt_count,hops=successful,
                backtracks=backtracks,terminal_reason=reason,decisions=decisions,
                checked=pending,negative_bits=negatives,unknown_bits=unknown,chosen_unknown=chosen_unknown,
                source=w.src,destination=w.dst,route='-'.join(map(str,route)))
