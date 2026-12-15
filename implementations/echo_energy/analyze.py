"""Analyze energy ratios with matched, topology-stratified resampling."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .core import OUT, SEEDS, D, split_rows
from .evaluate import check
from implementations.echo_cdf.train import rows as v1rows
from implementations.echo_cdf.experiment import digest
from implementations.onward_compare.shared import testing

ID=['split','block','view','method']
STRATA=['population','generator','speed_mps','post_tx_pct']
METRICS=['ddr','pdr','total_mj','air_mj','fixed_total','delay_contrib','hops_contrib',
         'control_mj','attempts','retries','tx_total_bytes','control_bytes',
         'range_fail','no_exit','loss_fail','backtracks','connected_at_injection']

def ratio(a,b):
    return a / b.replace(0,np.nan)

def summarize(df,by=(),tail=False):
    grp=df.groupby(ID+list(by),observed=True)
    tab=grp[METRICS].mean()
    tab['keys']=grp.key128.nunique()
    tab['observations']=grp.ddr.size()
    tab['delay_ms']=ratio(100*tab.delay_contrib,tab.pdr)
    tab['hops']=ratio(100*tab.hops_contrib,tab.pdr)
    if tail:
        tab['p95_ms']=grp.success_ms.quantile(.95,interpolation='higher')
    for col,e in [('radio','total_mj'),('data_ack','air_mj'),('fixed','fixed_total')]:
        tab[col+'_per_delivery']=ratio(tab[e]*100,tab.pdr)
        tab[col+'_per_ontime']=ratio(tab[e]*100,tab.ddr)
    tab['good_bits_per_j']=ratio(512*8*1000,tab.radio_per_delivery)
    tab['control_per_delivery_B']=ratio(100*tab.control_bytes,tab.pdr)
    tab['ctrl_pct']=100*tab.control_mj/tab.total_mj
    return tab.drop(columns=['delay_contrib','hops_contrib']).reset_index()

def load_trials(directed):
    name='directed' if directed else 'trials'
    cat={k:'category' for k in ['split','population','generator','key128','method','view','terminal_reason']}
    df=pd.read_csv(OUT/(name+'.csv.gz'),dtype=cat,usecols=lambda x:x!='route')
    fields=['key128','hello']+ID+['seed','deadline']
    assert not df.duplicated(fields).any()
    assert (df.tx_total_bytes==df.control_bytes+551*df.attempts+14*df.hops).all()
    assert (df.control_bytes==1368+df.hello_count*np.where(df.method.isin(['tuned','v1','rule','fixed','evo']),63,62)).all()
    assert (df.delivered==df.terminal_reason.eq('delivered')).all()
    # Independent checks in mJ from the logged physical quantities.
    tx=551*df.attempts+14*df.hops
    rx=551*df.rx_frames+14*df.hops
    np.testing.assert_allclose(df.air_mj,8*((tx+rx)*.00005+df.byte_m2*.0000001))
    np.testing.assert_allclose(df.constant_mj,8*((tx+rx)*.00005+tx*150**2*.0000001))
    sz=(df.control_bytes-1368)/df.hello_count
    np.testing.assert_allclose(df.control_mj,8*(df.control_bytes*.00230+
       (sz*df.hello_rx+1368*23)*.00005))
    assert (df.constant_mj+1e-9>=df.air_mj).all()
    expected=[r for r in split_rows('test') if not directed or r['replicate']<25]
    keys={(r['key128'],r['hello']) for r in expected}
    assert set(df.block)==({10,25} if directed else {0})
    methods=['rule','v1','tuned']+([] if directed else ['stop','greedy','local','fixed','evo','gat','rdqn'])
    assert set(zip(df.view,df.method))=={(v,m) for v in ('original','expanded') for m in methods}|{('mutual','tuned')}
    learned=json.loads((OUT/'selection.json').read_text())['setting'][0]!='rule'
    for (_,view,method),g in df.groupby(['block','view','method'],observed=True):
        multi=method in ('evo','gat','rdqn','v1') or (method=='tuned' and learned)
        has_d=method in ('stop','v1') or (method=='tuned' and learned)
        assert set(g.seed)==(set(SEEDS) if multi else {0})
        assert set(g.deadline)==(set(D) if has_d else {0})
        assert len(g)==len(keys)*(5 if multi else 1)*(4 if has_d else 1)
        assert set(map(tuple,g[['key128','hello']].drop_duplicates().to_numpy()))==keys
    df['pdr']=100.*df.delivered
    df['ddr']=0.
    for d in D:
        df['ddr']+=df.pdr*(df.elapsed_ms<=d)*np.where(df.deadline==0,.25,(df.deadline==d).astype(float))
    df['total_mj']=df.air_mj+df.control_mj
    df['fixed_total']=df.constant_mj+df.control_mj
    df['delay_contrib']=df.elapsed_ms*df.delivered
    df['hops_contrib']=df.hops*df.delivered
    df['success_ms']=df.elapsed_ms.where(df.delivered==1)
    for reason,col in [('range','range_fail'),('no_exit','no_exit'),('loss','loss_fail')]:
        df[col]=100.*(df.terminal_reason==reason)
    print(name,len(df),'verified')
    return df

def bootstrap(df):
    rng=np.random.default_rng(20261215)
    output=[]
    ref=['original_v1','expanded_v1','expanded_rule','original_tuned','mutual_tuned',
         'expanded_stop','expanded_rdqn','expanded_gat','expanded_evo','expanded_fixed']
    cols=['ddr','pdr','total_mj','air_mj','fixed_total']
    for split,x in df.groupby('split',observed=True):
        units=x.groupby(STRATA+['key128','view','method'],observed=True)[cols].mean().unstack(['view','method'])
        u=units.to_numpy()
        assert np.isfinite(u).all()
        samples=np.zeros((10000,u.shape[1]))
        groups=units.groupby(level=STRATA,observed=True).indices
        assert len(groups)==16
        for idx in groups.values():
            n=len(idx)
            samples+=rng.multinomial(n,np.full(n,1/n),size=len(samples))@u[idx]
        t=pd.DataFrame(np.vstack([u.mean(0),samples/len(u)]),columns=units.columns)
        def metrics(obj,label):
            v,m=label.split('_')
            a={k:obj[k,v,m].to_numpy() for k in cols}
            for key,c in [('radio','total_mj'),('data_ack','air_mj'),('fixed','fixed_total')]:
                a[key+'_per_ontime']=100*a[c]/a['ddr']
                a[key+'_per_delivery']=100*a[c]/a['pdr']
            return a
        target=metrics(t,'expanded_tuned')
        for r in ref:
            b=metrics(t,r)
            for k,val in target.items():
                diff=val-b[k]
                pct=100*(val/b[k]-1)
                res=dict(split=split,base=r,metric=k,delta=diff[0],relative_pct=pct[0])
                primary=r=='original_v1' and k in ('ddr','radio_per_ontime')
                for label,arr in [('abs',diff),('rel',pct)]:
                    e=.025/4
                    lo,hi,al,ah=np.quantile(arr[1:],[.025,.975,e,1-e])
                    res.update({label+'_lo':lo,label+'_hi':hi,
                                label+'_adj_lo':al if primary else None,label+'_adj_hi':ah if primary else None})
                if k=='ddr':
                    v,m=r.split('_')
                    gain=units['ddr','expanded','tuned']-units['ddr',v,m]
                    res.update(wins=(gain>0).sum(),losses=(gain<0).sum(),ties=(gain==0).sum())
                output.append(res)
    return pd.DataFrame(output)

def main():
    check()
    sets=[{r['key128'] for r in split_rows(s)} for s in ('train','dev','test')]
    sets+=[{r['key128'] for r in v1rows(s)} for s in ('train','dev','test','shift')]
    sets.append({r['key128'] for r in testing(100)})
    assert [len(z) for z in sets]==[3200,1200,2400,3200,800,1600,800,1600]
    assert sum(map(len,sets))==len(set.union(*sets))
    def put(df,name):
        df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.9f',lineterminator='\n')
    df=load_trials(False)
    put(summarize(df,tail=True),'metrics')
    put(summarize(df,['seed']),'seeds')
    put(summarize(df,STRATA+['hello']),'cells')
    put(summarize(df,['speed_mps']),'speed')
    put(bootstrap(df),'intervals')
    deadline=[]
    for d in D:
        x=df[(df.deadline==0)|(df.deadline==d)].copy()
        x['ddr']=x.pdr*(x.elapsed_ms<=d)
        deadline.append(summarize(x,tail=True).assign(deadline=d))
    put(pd.concat(deadline),'deadlines')
    normal=summarize(df[df.replicate<25],tail=True)
    del df,x
    directed=load_trials(True)
    put(pd.concat([normal[normal.method.isin(['v1','rule','tuned'])],
                   summarize(directed,tail=True)]),'asymmetry')
    files=['selection.json','cache_dev.csv','score_dev.csv','trials.csv.gz','directed.csv.gz',
           'metrics.csv','intervals.csv','asymmetry.csv']
    (OUT/'manifest.json').write_bytes(json.dumps({f:digest(OUT/f) for f in files},indent=2).encode())
if __name__=='__main__':main()
