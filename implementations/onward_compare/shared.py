"""Frozen protocol, common keys and transport for the follow-up experiment."""
from hashlib import sha256
import itertools
from pathlib import Path
import numpy as np
from implementations.onward import rollout as rl
from implementations.onward.world import World,Config,N,R,SIDE
from implementations.onward.routing import run_episode
from implementations.onward.mechanisms import negative_only
from implementations.onward.deadline import D,returns

SEEDS=rl.SEEDS
POLICIES=['greedy','local','fixed','evo','rdqn','gat','first','risk','stop','both']
EXTERNAL=['evo','rdqn','gat']
TITLES=['Greedy + R','Local + R','Fixed 1 B + R','Evo-QGeo*','RDQN-HERP*',
        'GAT-GRU-DDQN†','First gain','Risk only','Stop only','Stop + risk']
NAMES=dict(zip(POLICIES,TITLES))

def training(n):
    return list(rl.new_rows('rollout_train',n))

def testing(n):
    for row in rl.new_rows('rollout_validation',n):
        for p in (10,25):
            key=sha256(('onward-compare-v1|'+row['key128']).encode()).hexdigest()[:32]
            yield dict(row,split='compare_test',key128=key,hello=p)

def simulate(row):
    return World(row,Config(hello_loss=row['hello']/100))

def fields(r):
    return {k:r[k] for k in ('connected_at_injection','delivered','elapsed_ms','attempts',
              'tx_total_bytes','control_bytes','backtracks','terminal_reason','hops','route')}

def result(row,name,seed,r,intervened=-1,deadline=0):
    return dict(**row,policy=name,train_seed=seed,**fields(r),intervened=intervened,deadline=deadline)

def batch_features(actions,state):
    ref,others,x=rl.features(actions,state)
    # permutation-invariant state features for the value of retaining the option
    f=np.array([a.feature for a in actions])
    context=np.r_[1.,state[0]/16,state[1]/100,state[2],len(actions)/10,
                  ref.feature,f.mean(0),f.max(0),f.min(0)]
    return ref,others,x,context

def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()
