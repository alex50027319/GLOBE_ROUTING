"""Pre-specified clustered inference; each distinct mobility key has unit mass."""
from .train import OUT,rows
from .policy import D,SEEDS
from implementations.onward_compare.shared import testing
from .experiment import digest
import pandas as pd
import numpy as np
import json

STRATA=['population','generator','speed_mps','post_tx_pct']
IDS=STRATA+['key128']
LEARNERS=['cdf0','cdf1','once','gat','rdqn','evo']
POLICIES=LEARNERS+['greedy','local','fixed','stop','both','rule0','rule1']

def read(split):
    raw=pd.read_csv(OUT/(split+'.csv.gz'),dtype={'key128':str})
    keys=pd.DataFrame(rows(split))
    fields=keys.columns.tolist()
    assert not keys.duplicated(['key128','hello']).any()
    assert len(raw)==len(keys)*88 and raw[fields].drop_duplicates().merge(keys).shape[0]==len(keys)
    assert set(raw.policy)==set(POLICIES)
    cols=['key128','hello','policy','train_seed','deadline']
    assert not raw.duplicated(cols).any() and not raw[cols].isna().any().any()
    invariant=raw[raw.deadline==0]
    x=pd.concat([raw[raw.deadline>0],*[invariant.assign(deadline=d) for d in D]],ignore_index=True)
    assert set(x.deadline)==set(D) and not x.duplicated(cols).any()
    assert len(x)==len(keys)*4*37 and x.delivered.isin([0,1]).all()
    for p,g in x.groupby('policy'):
        assert set(g.train_seed)==(set(SEEDS) if p in LEARNERS else {0})
    x['ddr']=100.*(x.delivered.eq(1)&(x.elapsed_ms<=x.deadline))
    x['pdr']=100.*x.delivered
    x['delay_ms']=x.elapsed_ms.where(x.delivered==1)
    x['success_hops']=x.hops.where(x.delivered==1)
    x['intervene_pct']=100.*(x.intervened>0).where(x.intervened>=0)
    return x

def metrics(x,by):
    g=x.groupby(['split','policy']+by)
    cols=['ddr','pdr','delay_ms','success_hops','control_bytes','tx_total_bytes','attempts','backtracks','intervene_pct']
    tab=g[cols].mean()
    tab['n_keys']=g.key128.nunique()
    tab['p95_ms']=g.delay_ms.quantile(.95,interpolation='higher')
    tab['tx_per_ontime']=100*tab.tx_total_bytes/tab.ddr.replace(0,np.nan)
    tab['ctrl_per_success']=100*tab.control_bytes/tab.pdr.replace(0,np.nan)
    tab['ctrl_fraction']=100*tab.control_bytes/tab.tx_total_bytes
    return tab.reset_index()

def bootstrap(x,split):
    t=x.groupby(IDS+['policy'])[['ddr','pdr','tx_total_bytes']].mean().unstack('policy')
    assert t.notna().all().all()
    refs=[i for i in POLICIES if i!='cdf1']
    names=[]; vals=[]
    for metric in ['ddr','pdr','tx_total_bytes']:
        for base in refs:
            names.append((metric,'cdf1',base))
            vals.append(t[metric]['cdf1']-t[metric][base])
    for a,b in [('rule0','local'),('rule1','rule0'),('cdf0','rule0'),('both','stop'),('rule1','stop')]:
        names.append(('ddr',a,b));vals.append(t.ddr[a]-t.ddr[b])
    diff=np.stack(vals,axis=1)
    rng=np.random.default_rng(20261215)
    sim=np.zeros((10000,len(names)))
    groups=t.groupby(level=STRATA).indices
    assert len(groups)==16 and len(set(map(len,groups.values())))==1
    for idx in groups.values():
        n=len(idx)
        sim+=rng.multinomial(n,np.full(n,1/n),size=len(sim))@diff[idx]
    sim/=len(diff)
    quant=np.quantile(sim,[.025,.975,.025/len(refs),1-.025/len(refs)],axis=0)
    out=[]
    for j,(m,a,b) in enumerate(names):
        lo,hi,al,ah=quant[:,j]
        out.append(dict(split=split,metric=m,method=a,base=b,delta=diff[:,j].mean(),
                        lo=lo,hi=hi,adj_lo=al if j<len(refs) else None,adj_hi=ah if j<len(refs) else None,
                        won=int((diff[:,j]>0).sum()),lost=int((diff[:,j]<0).sum()),
                        tied=int((diff[:,j]==0).sum())))
    return pd.DataFrame(out)

def paired(x,split):
    out=[]
    ix=['key128','hello','deadline']
    for a,b in [('cdf1','stop'),('cdf1','rule1'),('cdf1','once'),('both','stop')]:
        cols=ix+(['train_seed'] if b in LEARNERS else [])
        pair=x[x.policy==a].merge(x[x.policy==b],on=cols,suffixes=('_a','_b'),validate='many_to_one')
        assert len(pair)==len(x[x.policy==a])
        z=pair[(pair.delivered_a==1)&(pair.delivered_b==1)]
        win=pair.ddr_a>pair.ddr_b;loss=pair.ddr_a<pair.ddr_b
        out.append(dict(split=split,method=a,base=b,repeated_observations=len(pair),changed_routes=(pair.route_a!=pair.route_b).sum(),
                        gains=win.sum(),losses=loss.sum(),common_success=len(z),
                        delay_diff=(z.elapsed_ms_a-z.elapsed_ms_b).mean(),
                        p95_a=z.elapsed_ms_a.quantile(.95),p95_b=z.elapsed_ms_b.quantile(.95)))
    return pd.DataFrame(out)

def main():
    keys=[{r['key128'] for r in rows(s)} for s in ['train','dev','test','shift']]+[{r['key128'] for r in testing(100)}]
    assert list(map(len,keys))==[3200,800,1600,800,1600] and len(set.union(*keys))==sum(map(len,keys))
    inputs=['test.csv.gz','shift.csv.gz','selection.json','development.csv']
    tabs={k:[] for k in ['metrics','deadline','sensitivity','cells','seeds','bootstrap','paired']}
    for split in ['test','shift']:
        x=read(split)
        for name,fields in [('metrics',[]),('deadline',['deadline']),('cells',STRATA+['hello','deadline']),('seeds',['train_seed'])]:
            tabs[name].append(metrics(x,fields))
        for field in [*STRATA,'hello','connected_at_injection']:
            tabs['sensitivity'].append(metrics(x,[field]).rename(columns={field:'value'}).assign(factor=field))
        tabs['bootstrap'].append(bootstrap(x,split))
        tabs['paired'].append(paired(x,split))
    for name,frames in tabs.items():
        pd.concat(frames,ignore_index=True).to_csv(OUT/(name+'.csv'),index=False,float_format='%.8f')
    (OUT/'data_sha.json').write_text(json.dumps({k:digest(OUT/k) for k in inputs},indent=2))
    print('Key separation, paired design and 13 complete policies verified.')
if __name__=='__main__':main()
