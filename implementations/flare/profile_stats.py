"""Summarize the separate transfer study with whole-run resampling."""
from .profiles import ARMS,PROFILES,SWEEP,generate
from .fit import archive
from .prepare import OUT,sha
from .select import save
from pathlib import Path
import pandas as pd
import numpy as np
import sys,tempfile,json
def evaluate(src=None,extended=False):
    if src:archive(src,'profiles.csv')
    d=pd.read_csv(OUT/'profiles.csv.gz')
    assert len(d)==200 and not d.duplicated(['seed','policy']).any() and (d.sent==150).all()
    assert d.groupby('seed').trace_sha256.nunique().eq(1).all() and d.groupby('seed').size().eq(10).all()
    assert set(d.policy)==set(ARMS)
    if extended:
        if src:archive(src,'sweep.csv')
        s=pd.read_csv(OUT/'sweep.csv.gz')
        assert len(s)==1280 and not s.duplicated(['profile','seed','policy']).any() and (s.sent==150).all()
        assert set(s.profile)==set(SWEEP) and set(s.policy)==set(ARMS[:8])
        d=pd.concat([d,s],ignore_index=True)
    delay=d[[f'd{k}' for k in range(150)]].to_numpy()/1e6
    assert ((delay>0).sum(1)==d.delivered).all() and (delay>=0).all()
    d['pdr']=100*d.delivered/150
    d['ddr8']=100*((delay>0)&(delay<=8)).mean(1)
    d['tx_ms']=1000*d.tx_s/150
    d['copies']=d.duplicates/1.5
    d['event_uj']=d.hello*2.1+d.hello_rx*.26+d.data_frames*.46+d.data_rx*.12
    d.loc[d.policy.isin(['aodv','olsr'])|(d.profile=='xue'),'event_uj']=np.nan
    d['delay_ms']=delay.sum(1)/d.delivered
    rng=np.random.default_rng(7411)
    w=rng.multinomial(10,[.1]*10,20000)
    rows=[]
    configs={**PROFILES,**SWEEP} if extended else PROFILES
    for name,(n,side,speed,r,dur,per,sz,first) in configs.items():
        a=d[d.profile==name]
        arms=ARMS if name in PROFILES else ARMS[:8]
        assert len(a)==len(arms)*10 and (a.total_j>=.273*3*n*dur-1e-3).all()
        with tempfile.TemporaryDirectory() as directory:
            generate(Path(directory),name)
            for i in range(10):
                file=Path(directory)/str(i)
                u,v,k=map(int,file.read_text().splitlines()[0].split())
                bb=a[a.seed==k]
                assert len(bb)==len(arms) and (bb.src==u).all() and (bb.dst==v).all()
                assert (bb.trace_sha256==sha(file)).all()
        for p in arms:
            g=a[a.policy==p].sort_values('seed')
            if p not in ('aodv','olsr'):
                assert (g.data_frames==g.attempts+g.broadcasts).all() and (g.acked+g.drops==g.attempts).all()
            x=delay[g.index]
            res=dict(profile=name,policy=p,n=len(g),sent=g.sent.sum(),received=g.delivered.sum(),
                pdr=g.pdr.mean(),ddr8=g.ddr8.mean(),mean_ms=x[x>0].mean(),p95_ms=np.quantile(x[x>0],.95),
                tx_ms=g.tx_ms.mean(),copies=g.copies.mean(),event_uj=g.event_uj.mean(),
                joules=g.total_j.mean(),j_delivered=g.total_j.sum()/g.delivered.sum(),
                decisions=g.decisions.sum(),changes=g.changed.sum(),direct=int((g[[f'h{k}' for k in range(150)]]==1).to_numpy().sum()))
            for metric in ['pdr','ddr8']:
                z=a[a.policy=='mc'].sort_values('seed')[metric].to_numpy()-g[metric].to_numpy()
                l,h=np.quantile(w@z/10,[.025,.975])
                res.update({metric+'_delta':z.mean(),metric+'_lo':l,metric+'_hi':h})
            rows.append(res)
    df=pd.DataFrame(rows)
    save(df[df.profile.isin(PROFILES)],'transfer')
    if extended:
        save(df[(df.profile!='xue')&df.policy.isin(ARMS[:8])],'sweep')
        metrics=[]
        e=d[(d.profile!='xue')&d.policy.isin(ARMS[:8])]
        assert len(e)==1360
        for metric in ('pdr','ddr8','tx_ms','event_uj','delay_ms'):
            x=e.groupby(['seed','policy'])[metric].mean().unstack()
            assert len(x)==10
            for p in ARMS[:8]:
                z=x.mc-x[p]; l,h=np.quantile(w@z.to_numpy()/10,[.025,.975])
                metrics.append(dict(metric=metric,policy=p,mean=x[p].mean(),difference=z.mean(),lo=l,hi=h))
        save(pd.DataFrame(metrics),'sweep_mean')
        print(pd.DataFrame(metrics).round(3).to_string(index=False))
    df=df[df.profile.isin(PROFILES)]
    print(df[['profile','policy','received','pdr','ddr8','mean_ms','pdr_delta','pdr_lo','pdr_hi','decisions','changes']].round(2).to_string(index=False))
    paths=[OUT/'transfer.csv',OUT/'profiles.csv.gz',OUT/'models/new.dat']+[Path('implementations/flare')/s for s in ['profiles.py','profile_run.py','profile_stats.py','literature.py']]
    if extended:paths.extend([OUT/'sweep.csv.gz',OUT/'sweep.csv',OUT/'sweep_mean.csv',Path('implementations/flare/profiles.sh')])
    (OUT/'transfer.json').write_bytes((json.dumps(dict(settings=configs,draws=20000,sampling_seed=7411,
        profiles=len(configs),injections=len(d)*150,runs=len(d),sha256={p.as_posix():sha(p) for p in paths}),indent=2)+'\n').encode())
if __name__=='__main__':evaluate(Path(sys.argv[1]) if len(sys.argv)>1 else None,True)
