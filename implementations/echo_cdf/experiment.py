"""Selection on independent environments, then locked paired replay."""
import argparse,time,json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
import numpy as np
import pandas as pd
from .policy import D,SEEDS,CDF,Rule,evaluate,RadioWorld,load_model,run_episode
from .train import OUT,OLD,rows
from implementations.onward_compare import stop
from implementations.onward_compare.shared import result
from implementations.onward.mechanisms import negative_only
from implementations.onward.rollout import greedy

WEIGHTS=(0.,.012,.04,.12,.35,-.04,-.12,-.35)
def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def init(out,phase):
    global models,selection,external,stage,Adapt,base
    stage=phase
    models={(b,s):load_model(out/'models'/f'cdf_{b}_{s}.npz') for b in (0,1) for s in SEEDS}
    if phase=='dev':return
    selection=json.loads((out/'selection.json').read_text())
    stop.load(OLD/'stopping.npz')
    external={}
    import torch
    from implementations.onward_compare.external import build,Adapt,base,set_batch
    set_batch()
    torch.set_num_threads(1)
    for s in SEEDS:
        for name in ('evo','rdqn','gat'):
            p=build(name,s,'cpu')
            if name=='evo':
                arr=json.loads((OLD/f'evo_{s}.json').read_text())
                p.q_table=defaultdict(float,{(tuple(k),tuple(a)):q for k,a,q in arr})
            else:
                with np.load(OLD/f'{name}_{s}.npz',allow_pickle=False) as f:
                    p.online.load_state_dict({k:torch.from_numpy(v) for k,v in f.items()})
                p.online.eval()
            external[name,s]=p

def reward(r,d):
    return r['delivered']*float(r['elapsed_ms']<=d)

def single(pair):
    i,row=pair
    w=RadioWorld(row)
    output=[]
    def add(name,r,s=0,d=0,k=-1):
        if stage=='dev':
            return output.append((name,np.mean([reward(r,a) for a in D]) if d==0 else reward(r,d),r['delivered'],r['tx_total_bytes']))
        output.append(result(row,name,s,r,k,d))
    if stage!='dev':
        for name,kind,rank in [('greedy','local_R',greedy),('local','local_R',None),
                               ('fixed','set1fixed_R',negative_only)]:
            add(name,run_episode(w,kind,ranker=rank))
        cache={}
        for j,d in enumerate(D):
            for name in ('stop','both'):
                old=stop.Stop(name,j,cache)
                add(name,run_episode(w,'local_R',ranker=old),0,d,int(old.used))
        for (name,s),p in external.items():
            p.reset(s+i)
            add(name,run_episode(w,base(name),ranker=Adapt(p,name)),s)
        if stage=='replay':return output
    for b in (0,1):
        add('rule'+str(b),evaluate(w,Rule(b)))
        weights=WEIGHTS if stage=='dev' else [selection['weights'][str(b)]]
        for s in SEEDS:
            cache={}
            for d in D:
                for weight in weights:
                    name=f'cdf{b}'+(f'_{weight}' if stage=='dev' else '')
                    pi=CDF(b,models[b,s],d,weight,cache)
                    z=evaluate(w,pi)
                    add(name,z,s,d,pi.changes)
                if stage!='dev' and b==selection['byte']:
                    pi=CDF(b,models[b,s],d,weight,cache,once=True)
                    z=evaluate(w,pi)
                    add('once',z,s,d,pi.changes)
    return output

def validate_original(out,df):
    cols=['key128','hello','policy','train_seed','deadline']
    measures=['delivered','elapsed_ms','attempts','route','tx_total_bytes','control_bytes','backtracks','hops','terminal_reason']
    old=pd.concat([pd.read_csv(f,dtype={'key128':str}) for f in [OLD/'rules.csv.gz',*sorted(OLD.glob('external_*.csv.gz'))]])
    a=old.set_index(cols).loc[df.set_index(cols).index,measures]
    b=df.set_index(cols)[measures]
    pd.testing.assert_frame_equal(a,b,check_dtype=False)
    print('Replay verified',len(df))

def selection(out,raw):
    df=pd.DataFrame(raw,columns=['policy','ddr','pdr','bytes'])
    tab=df.groupby('policy').mean()
    tab.to_csv(out/'development.csv')
    weights={}
    values={}
    for b in (0,1):
        w=max(WEIGHTS,key=lambda v:tab.loc[f'cdf{b}_{v}','ddr'])
        weights[b]=w
        values[b]=float(tab.loc[f'cdf{b}_{w}','ddr'])
    win=int(values[1]-values[0]>.002)
    doc=dict(byte=win,weights=weights,dev_ddr=values,sha={f.name:digest(f) for f in sorted((out/'models').glob('cdf_*.npz'))},
             code_sha={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py')) if p.name in ('train.py','policy.py','experiment.py')})
    (out/'selection.json').write_text(json.dumps(doc,indent=2))
    print(tab,win,weights)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['dev','test','shift','replay'])
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--out',type=Path,default=OUT)
    a=p.parse_args();out=a.out
    if a.phase!='dev':
        sel=json.loads((out/'selection.json').read_text())
        assert all(digest(out/'models'/k)==v for k,v in sel['sha'].items())
        assert all(digest(Path(__file__).parent/k)==v for k,v in sel['code_sha'].items())
        d=json.loads((OLD/'runtime.json').read_text())
        assert 'A100' in d['accelerator'] and all(digest(OLD/k)==v for k,v in d['output_sha256'].items())
    if a.phase=='replay':
        from implementations.onward_compare.shared import testing
        data=[(i,r) for i,r in enumerate(testing(100)) if i%100<4]
    else:data=list(enumerate(rows(a.phase)))
    t=time.monotonic();raw=[]
    with ProcessPoolExecutor(a.jobs,initializer=init,initargs=(out,a.phase)) as pool:
        for i,batch in enumerate(pool.map(single,data,chunksize=8)):
            raw.extend(batch)
            if (i+1)%400==0:print(a.phase,i+1,len(raw),round(time.monotonic()-t,1),flush=True)
    if a.phase=='dev':return selection(out,raw)
    df=pd.DataFrame(raw)
    if a.phase=='replay':return validate_original(out,df)
    df.to_csv(out/(a.phase+'.csv.gz'),index=False,compression={'method':'gzip','mtime':1})
    print(a.phase,'done',len(df),round(time.monotonic()-t,1))
if __name__=='__main__':main()
