"""Frozen, paired analysis. Durations d0..d11 equal zero only for a missing first arrival."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from .prepare import OUT,FIXED,CHANNELS,sha,LEGACY
from .select import read,save
from .fit import archive,load,returns
from implementations.echo_ns3.analyze import stats,group,validate,DELAY,IDLE
from implementations.echo_ns3.run import COLUMNS
from implementations.echo_rl.simulate import EXTRAS
ALL=['fast','adaptive','short','rule','warm','one','learn']
SG=['sg','sgplus','sgnow','cap','fr','aodv','olsr','geo','geor','evo','evor']
DRAWS=20000

def audit(split='test'):
    chosen=json.loads((OUT/'selected.json').read_text())
    for name,h in chosen['hashes'].items():assert sha(Path(name))==h,name
    keys=pd.read_csv(OUT/(split+'_keys.csv'))
    sets=[pd.read_csv(x).key for name in ('EchoNS3','EchoRL','Flare') for x in Path('review',name).glob('*_keys.csv')]
    assert pd.concat(sets).is_unique
    assert len(keys)==640 and keys.seed.is_unique
    assert keys.groupby(['pop','family','speed']).size().tolist()==[80]*8
    return keys.sort_values('seed').reset_index(drop=True)

def check(raw,sg,keys):
    d=validate(raw[COLUMNS],keys,80,policies=ALL)
    idx=pd.MultiIndex.from_frame(sg[['seed','channel','policy']])
    expected=pd.MultiIndex.from_product([keys.seed,FIXED,SG])
    assert len(idx)==len(expected) and idx.is_unique and idx.isin(expected).all()
    assert np.isfinite(sg.select_dtypes('number')).all().all()
    c=sg[~sg.policy.isin(['aodv','olsr'])]
    assert ((c.acked+c.drops==c.attempts)&(c.data_frames==c.attempts+c.broadcasts)).all()
    assert (sg.total_j>=IDLE-1e-7).all() and (sg.sent==12).all()
    sg=sg.merge(keys,on=['seed','src','dst'],validate='many_to_one')
    assert len(sg)==len(expected)
    obs=sg[DELAY].to_numpy()
    assert (obs>=0).all() and ((obs>0).sum(1)==sg.delivered).all()
    for k in (4,6,8,10,15,25,50,100):
        sg[f'ok{k}']=((obs>0)&(obs<=k*1e6)).sum(1)
    sg['last_j']=sg.total_j-sg.warm_j
    sg['active_mj']=(sg.total_j-IDLE)*1000
    d=d.merge(raw[['seed','channel','policy',*EXTRAS]],on=['seed','channel','policy'],validate='one_to_one')
    d=pd.concat([d,sg],ignore_index=True)
    assert (d.groupby(['seed','channel']).masks.nunique()==1).all()
    assert (d[~d.policy.isin(['aodv','olsr'])].groupby('seed').hello.nunique()==1).all()
    assert ((d.swapped+d.casts<=d.decisions)&(d.changed<=d.decisions)).all()
    for p,k in d.groupby('policy'):
        assert (k.budget==(3 if p in ['rule','learn','warm','sgplus','cap','fr','evor','geor'] else 1)).all()
    return d

def training():
    raw=load()
    r,m=returns(raw)
    df=pd.concat([read('train2'),read('train3')])
    assert len(df)==640*3 and not df.duplicated(['seed','channel']).any()
    assert set(df.seed)==set(pd.read_csv(OUT/'train_keys.csv').seed)
    assert set(df.channel)=={'p10','p25','switch'}
    idx=pd.MultiIndex.from_arrays([raw[:,0].astype(int),np.array(CHANNELS)[raw[:,1].astype(int)]])
    parent=df.set_index(['seed','channel']).loc[idx]
    t=raw[:,147:156:3]
    np.testing.assert_allclose(t[np.arange(len(raw)),raw[:,158].astype(int)],
        parent[DELAY].to_numpy()[np.arange(len(raw)),raw[:,156].astype(int)]/1e6,atol=3e-6)
    assert (raw[:,2]==parent.budget.to_numpy()).all()
    hits=(t>0)&(t<=8)
    out=pd.DataFrame(dict(seed=raw[:,0],channel=idx.get_level_values(1),budget=raw[:,2],
            actions=m.sum(1),flip=hits.any(1)&((m==1)&~hits).any(1)))
    save(out.groupby(['channel','budget']).agg(states=('actions','size'),returns=('actions','sum'),
         flips=('flip','sum'),keys=('seed','nunique')).reset_index(),'training')

def design(keys):
    rng=np.random.default_rng(61215)
    w=np.empty((DRAWS,len(keys)),np.float32)
    for ids in keys.groupby(['pop','family','speed']).indices.values():
        w[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),DRAWS)
    assert np.all(w.sum(1)==len(keys))
    return w

def intervals(d,keys):
    w=design(keys)
    out=[]
    pairs=[('learn',ref) for ref in ALL+SG if ref!='learn']+[('short','sg'),('short','sgplus'),('short','sgnow'),('short','fast'),('warm','rule'),('cap','fast'),('fr','cap'),('rule','fr')]
    for ch in ['fixed',*CHANNELS]:
        block=d[d.channel.isin(FIXED)] if ch=='fixed' else d[d.channel==ch]
        x={p:b.groupby('seed').sum(numeric_only=True) for p,b in block.groupby('policy')}
        n=24 if ch=='fixed' else 12
        mats=[];names=[]
        for a,b in pairs:
            if a not in x or b not in x:continue
            u,v=x[a],x[b]
            assert np.array_equal(u.index,keys.seed) and u.index.equals(v.index) and (u.sent==n).all() and (v.sent==n).all()
            for key,z in [('ddr8',(u.ok8-v.ok8)*100/n),('pdr',(u.delivered-v.delivered)*100/n),
                ('dupes',(u.duplicates-v.duplicates)*100/n),('tx',(u.tx_s-v.tx_s)*1000/n),
                ('frames',(u.data_frames-v.data_frames)/n),('energy',(u.total_j-v.total_j)*12000/n)]:
                mats.append(z.to_numpy())
                names.append((a,b,key))
        data=np.column_stack(mats)
        delta=w.astype(float)@data/len(keys)
        for j,(a,b,key) in enumerate(names):
            primary=ch in FIXED and a=='learn' and b=='fast' and key=='ddr8'
            q=.0125 if primary else .025
            lo,hi=np.quantile(delta[:,j],[q,1-q])
            z=data[:,j]
            out.append(dict(channel=ch,policy=a,ref=b,metric=key,primary=primary,coverage=1-2*q,
                estimate=z.mean(),lo=lo,hi=hi,positive=int((z>0).sum()),negative=int((z<0).sum()),ties=int((z==0).sum())))
    tab=pd.DataFrame(out)
    save(tab,'paired')
    print(tab.query("primary or (channel=='fixed' and metric=='ddr8')").round(3).to_string(index=False))

def analyze(source=None):
    keys=audit()
    if source:
        for tag in ['reference','short','proposed','switch','matched','native','literature']:archive(source,tag+'.csv')
    training()
    raw=pd.concat([read(s) for s in ['reference','short','proposed']],ignore_index=True)
    d=check(raw,pd.concat([read(s) for s in ['switch','matched','native','literature']],ignore_index=True),keys)
    save(group(d,['policy','channel']),'metrics')
    save(group(d,['policy','channel','pop','family','speed']),'cells')
    save(group(d[d.channel.isin(FIXED)],['policy','pop','family','speed']),'strata')
    fixed=d[d.channel.isin(FIXED)]
    rows=[]
    for p,g in fixed.groupby('policy'):
        rows.append(dict(**stats(g),policy=p,terrains=g.seed.nunique(),intervention=100*g.changed.sum()/max(1,g.decisions.sum())))
    tab=pd.DataFrame(rows).rename(columns={'topologies':'runs'})
    save(tab,'fixed')
    print(tab[['policy','ddr8','pdr','p95_ms','dupes_per100','tx_ms_per_packet','j_timely','intervention']].round(3).to_string(index=False))
    intervals(d,keys)
    src=Path('deliverables/model_selection_colab_20260907/final_results/summaries/overall_seed_metrics.csv')
    old=pd.read_csv(src).query('method=="SwitchGLOBE Exact"')
    assert len(old)==5
    save(old,'historical')
    paths=[*OUT.glob('*.gz'),*OUT.glob('*.csv'),*OUT.glob('models/*'),OUT/'selected.json',OUT/'PLAN.md',src,
        *[Path('implementations/flare')/f for f in ('fit.py','prepare.py','switch_fit.py','switch.h','extra.py','literature.py','analyze.py','run.py','build.py','build.sh','select.py')],
        LEGACY/'models/q1.dat',Path('implementations/onward/mobility.py'),
        *[Path('implementations/echo_rl')/f for f in ('build.py','control.h','simulate.py','followup.py')],
        *[Path('implementations/echo_ns3')/f for f in ('experiment.cc','analyze.py','policy.h')]]
    info=dict(ns3='3.46-2',runs=len(d),injections=int(d.sent.sum()),keys=len(keys),draws=DRAWS,
              sha256={p.as_posix():sha(p) for p in sorted(paths)})
    (OUT/'manifest.json').write_bytes((json.dumps(info,indent=2)+'\n').encode())

if __name__=='__main__':analyze(Path(sys.argv[1]) if len(sys.argv)>1 else None)
