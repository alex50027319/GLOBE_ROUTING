"""Replay the repository's external agents in the same 3D packet simulator."""
import argparse, json, random, time
import torch
import pandas as pd
from .shared import *
from implementations.lite_globe.baselines import (EvoQGeoAdaptedPolicy,
     RdqnHerpAdaptedPolicy,GatGruDdqnPolicy)
from implementations.lite_globe.baselines.external_rl import candidate_feature_matrix
from implementations.lite_globe.baselines import rdqn_herp,gat_gru_ddqn

def observation(actions,state):
    # The baseline code uses only the length of the two-dimensional differences.
    # Project onto a radial coordinate that preserves both 3D distances exactly.
    x=np.zeros((N,6),np.float32)
    e=np.zeros((N,2),np.float32)
    mask=np.zeros(N+1,bool)
    risk=np.zeros((N,4),np.float32)
    fwd=np.zeros((N,2),np.float32)
    d=actions[0].feature[9]
    for a in actions:
        j=a.node
        mask[j]=True
        x[j,0]=d-a.feature[10]
        e[j,0]=1-a.feature[1]
        onward=1. if a.bit is None else float(a.bit)
        risk[j]=[a.feature[1],a.feature[2],1.,onward]
        fwd[j]=[onward,0.]
    obs={'neighbor_features':x,'edge_features':e,'action_mask':mask,
         'packet_features':np.array([d,0,1-state[0]/16,state[0]/16],np.float32),
         'self_features':np.zeros(6,np.float32),'candidate_risk_features':risk,
         'candidate_forwardability':fwd}
    return obs

def cached_batch(obs,drop_action,device):
    pairs=[(o['matrix'],o['mask']) if 'matrix' in o else
           candidate_feature_matrix(o,drop_action)[:2] for o in obs]
    return tuple(torch.as_tensor(np.stack(v),device=device) for v in zip(*pairs))

def set_batch():
    # Reuse the exact candidate transform in replay, no changes to source files.
    rdqn_herp._batch=cached_batch
    gat_gru_ddqn._batch=cached_batch

def forward_only(module,args,out):
    # A policy may only choose a forward action at a choice point.
    return torch.cat((out[:,:-1],torch.full_like(out[:,-1:],-1e4)),dim=1)

def build(name,seed,device):
    torch.manual_seed(seed); random.seed(seed)
    if name=='evo': return EvoQGeoAdaptedPolicy(N)
    cls=RdqnHerpAdaptedPolicy if name=='rdqn' else GatGruDdqnPolicy
    model=cls(N,device=device,n_step=1,hidden_dim=64)
    for net in (model.online,model.target):
        net.register_forward_hook(forward_only)
    return model

class Adapt:
    def __init__(self,model,name,rng=None,eps=0.):
        self.model=model
        self.name=name
        self.rng=rng
        self.eps=eps
        self.trace=[]
    def __call__(self,actions,state):
        if len(actions)==1: return actions[0]
        obs=observation(actions,state)
        if self.name!='evo':
            matrix,mask,_=candidate_feature_matrix(obs,N)
            obs={'matrix':matrix,'mask':mask}
        if self.rng is not None and self.rng.random()<self.eps:
            selected=actions[int(self.rng.integers(len(actions)))]
        else:
            j=self.model.act(obs)
            selected=next(a for a in actions if a.node==j)
        if self.rng is not None:
            self.trace.append((obs,selected,state))
        return selected

def base(name):
    return 'set1fixed_R' if name=='evo' else 'local_R'

def learn_one(w,model,name,episode_seed,rng,eps):
    model.reset(episode_seed)
    rule=Adapt(model,name,rng,eps)
    r=run_episode(w,base(name),ranker=rule)
    for i,(obs,a,st) in enumerate(rule.trace):
        terminal=i+1==len(rule.trace)
        nxt=obs if terminal else rule.trace[i+1][0]
        reward=0.
        if terminal:
            reward=.25*sum(r['elapsed_ms']<=d and r['delivered'] for d in D)+.2*r['delivered']-.02*r['backtracks']
        end=r['elapsed_ms'] if terminal else rule.trace[i+1][2][1]
        reward-=.012*(end-st[1])/5
        if name=='evo':
            model.update(obs,a.node,reward,nxt,terminal,delivered=bool(terminal and r['delivered']),
                         dropped=bool(terminal and not r['delivered']))
        else:
            model.observe(obs,a.node,reward,nxt,terminal,1.-a.feature[2])
            if model.environment_steps%4==0:
                loss=model.learn(64)
                if loss is not None and not np.isfinite(loss): raise ValueError('non-finite loss')
    return len(rule.trace)

def seed_run(path,seed,n,m,device,names):
    import pickle
    started=time.monotonic()
    path.mkdir(parents=True,exist_ok=True)
    set_batch()
    torch.set_num_threads(1)
    models={k:build(k,seed,device) for k in names}
    rng={k:np.random.default_rng(seed) for k in names}
    rows=training(n)
    np.random.default_rng(seed).shuffle(rows)
    env_steps={k:0 for k in names}
    for i,row in enumerate(rows):
        w=World(row)
        for k,p in models.items():
            eps=.35-.32*i/max(len(rows)-1,1)
            env_steps[k]+=learn_one(w,p,k,seed+2000000+i,rng[k],eps)
        if (i+1)%400==0: print(seed,i+1,'train worlds',round(time.monotonic()-started,1),flush=True)
    meta={'seed':seed,'worlds':len(rows),'device':device,'steps':env_steps,'updates':{},
          'torch':str(torch.__version__),'accelerator':torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'}
    for name,p in models.items():
        basepath=path/f'{name}_{seed}'
        if name=='evo':
            meta['updates'][name]=env_steps[name]
            table=[(list(s),list(a),float(q)) for (s,a),q in p.q_table.items()]
            basepath.with_suffix('.json').write_text(json.dumps(table))
        else:
            meta['updates'][name]=p.updates
            p.online.cpu().eval()
            p.device=torch.device('cpu')
            with torch.no_grad():
                np.savez_compressed(basepath.with_suffix('.npz'),**{k:v.numpy() for k,v in p.online.state_dict().items()})
    meta['train_seconds']=time.monotonic()-started
    results=[]
    for i,row in enumerate(testing(m)):
        w=simulate(row)
        for k,p in models.items():
            p.reset(seed+i)
            r=run_episode(w,base(k),ranker=Adapt(p,k))
            results.append(result(row,k,seed,r))
        if (i+1)%800==0: print(seed,i+1,'test worlds',round(time.monotonic()-started,1),flush=True)
    pd.DataFrame(results).to_csv(path/f'external_{seed}.csv.gz',index=False)
    meta['seconds']=time.monotonic()-started
    (path/f'training_{seed}.json').write_text(json.dumps(meta,indent=2))
    print(meta,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('--train',type=int,default=200)
    p.add_argument('--test',type=int,default=100)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--seed',type=int,required=True)
    a=p.parse_args()
    seed_run(a.out,a.seed,a.train,a.test,a.device,EXTERNAL)
