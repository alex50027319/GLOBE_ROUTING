"""Audit pairing and compute topology-clustered statistics before plotting."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from .shared import *
from implementations.onward.experiment import keys

def read_data(out):
    def read(path):
        return pd.read_csv(path,dtype={'key128':str})
    sim=read(out/'rules.csv.gz')
    pieces=[sim]
    for s in SEEDS:
        f=read(out/f'external_{s}.csv.gz')
        assert set(f.train_seed)=={s} and set(f.policy)==set(EXTERNAL)
        record=json.loads((out/f'training_{s}.json').read_text())
        assert record['worlds']==3200 and all(v>0 for v in record['updates'].values())
        pieces.append(f)
    x=pd.concat(pieces,ignore_index=True)
    assert set(x.policy)==set(POLICIES)
    assert len(x)==108800 and not x.duplicated(['key128','hello','deadline','train_seed','policy']).any()
    assert x.groupby(['key128','hello']).size().eq(34).all()
    assert x.groupby('key128').connected_at_injection.nunique().eq(1).all()
    assert (x.tx_total_bytes==x.control_bytes+551*x.attempts+14*x.hops).all()
    assert (x.backtracks<=1).all() and (x.hops<=16).all()
    assert (x.delivered==x.terminal_reason.eq('delivered')).all()
    expected=pd.DataFrame(list(testing(100)))
    assert len(expected)==3200 and x.key128.nunique()==1600
    cols=expected.columns.tolist()
    pd.testing.assert_frame_equal(expected.sort_values(cols).reset_index(drop=True),
        x[cols].drop_duplicates().sort_values(cols).reset_index(drop=True))
    used={r['key128'] for r in training(200)}
    used.update(r['key128'] for s in ('dev','sizing','confirm') for r in keys(s))
    assert not used&set(x.key128)
    invariant=x[x.deadline==0]
    y=pd.concat([x[x.deadline!=0],*[invariant.assign(deadline=d) for d in D]],ignore_index=True)
    assert len(y)==281600
    assert y.groupby(['key128','hello','deadline','policy']).size().to_frame('n').reset_index().eval(
        'n > 0').all()
    sizes=y.groupby(['policy','train_seed','deadline','hello']).size()
    assert (sizes==1600).all() and len(sizes)==176
    y['ddr']=((y.delivered==1)&(y.elapsed_ms<=y.deadline)).astype(float)*100
    y['pdr']=100.*y.delivered
    y['success_ms']=y.elapsed_ms.where(y.delivered==1)
    y['exit_pct']=100.*(y.terminal_reason=='no_exit')
    # The temporal comparator carries a 64-float state. Report a sensitivity cost,
    # while keeping all primary data frames fixed at 551 B in the simulation.
    y['state_charge_B']=y.tx_total_bytes+256*y.attempts*(y.policy=='gat')
    y['intervention_pct']=100.*y.intervened.where(y.intervened>=0)
    return y

def summary(y,groups):
    g=y.groupby(groups+['policy'],observed=True,sort=False)
    tab=g.agg(keys=('key128','nunique'),pdr=('pdr','mean'),ddr=('ddr','mean'),
              mean_tx_B=('tx_total_bytes','mean'),header_proxy_B=('state_charge_B','mean'),
              control_B=('control_bytes','mean'),attempts=('attempts','mean'),
              no_exit=('exit_pct','mean'),intervention=('intervention_pct','mean'),
              p50_ms=('success_ms','median'))
    tab['p95_ms']=g.success_ms.quantile(.95)
    tab['connected_pdr']=y[y.connected_at_injection==1].groupby(groups+['policy']).pdr.mean()
    tab['bytes_per_deadline_delivery']=tab.mean_tx_B/(tab.ddr/100).replace(0,np.nan)
    return tab.reset_index()

def paired(y,reps=10000):
    # First average repeat measurements per topology. Use common resamples for
    # both HELLO losses, deadlines, and training seeds.
    levels=['population','generator','speed_mps','post_tx_pct','key128']
    cols=['policy','deadline']
    p=y.pivot_table(index=levels,columns=cols,values='ddr',aggfunc='mean')
    assert len(p)==1600 and not p.isna().any().any()
    result=[]
    rng=np.random.default_rng(309041)
    for pop in ['all','ordinary','bottleneck']:
        selected=p if pop=='all' else p[p.index.get_level_values('population')==pop]
        z=np.stack([selected[k].to_numpy() for k in POLICIES],axis=1)
        z=np.concatenate((z.mean(axis=2,keepdims=True),z),axis=2)
        delta=z[...]-z[:,[-1],:]
        boot=np.zeros((reps,len(POLICIES),len(D)+1))
        for _,idx in selected.groupby(level=[0,1,2,3]).indices.items():
            assert len(idx)==100
            w=rng.multinomial(100,np.full(100,.01),size=reps)
            boot+=(w@delta[idx].reshape(100,-1)).reshape(boot.shape)/len(selected)
        lo,hi=np.quantile(-boot,[.025,.975],axis=0)
        slo,shi=np.quantile(-boot,[.025/9,1-.025/9],axis=0)
        for i,k in enumerate(POLICIES[:-1]):
            for j,d in enumerate([0,*D]):
                result.append(dict(population=pop,deadline=d,reference=k,
                   delta_pp=-delta[:,i,j].mean(),lo=lo[i,j],hi=hi[i,j],
                   family_lo=slo[i,j],family_hi=shi[i,j],nkeys=len(selected)))
    return pd.DataFrame(result)

def main(out):
    meta=out/'runtime.json'
    if meta.exists():
        doc=json.loads(meta.read_text())
        assert 'A100' in doc['accelerator']
        assert all(digest(out/k)==v for k,v in doc['output_sha256'].items())
    y=read_data(out)
    frames={'overall':summary(y,[]),'by_deadline':summary(y,['population','deadline']),
            'by_seed':summary(y,['train_seed']),'by_hello':summary(y,['hello','population']),
            'by_condition':summary(y,['population','generator','speed_mps','post_tx_pct','hello','deadline']),
            'paired':paired(y)}
    for name,v in frames.items(): v.to_csv(out/(name+'.csv'),index=False)
    print(frames['overall'].sort_values('ddr',ascending=False).round(3).to_string(index=False))
    print(frames['paired'].query('population=="all" and deadline==0').round(4).to_string(index=False))

if __name__=='__main__':
    main(Path(sys.argv[1]))
