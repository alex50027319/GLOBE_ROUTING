"""Validate the paired design, count unique arrivals, bootstrap whole topologies."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import numpy as np
import pandas as pd
from .run import CHANNELS, POLICIES, COLUMNS
from .prepare import OUT, sha

DELAY=[f'd{i}' for i in range(12)]
HOPS=[f'h{i}' for i in range(12)]
IDLE=24*.273*3*3.5
B=10000

EXTRA=['redirect','wide','rescue','adaptive','light','fast']

def validate(raw,keys,n,wide=False,policies=POLICIES):
    assert raw.columns.tolist()==COLUMNS
    assert not raw.isna().any().any()
    assert len(keys)==8*n and keys.seed.is_unique and keys.key.is_unique
    assert keys.groupby(['pop','family','speed']).size().tolist()==[n]*8
    assert set(raw.seed)==set(keys.seed)
    assert not raw.duplicated(['seed','channel','policy']).any()
    targets={(c,p) for c in CHANNELS for p in policies}
    if wide: targets.add(('soft','wide'))
    assert set(zip(raw.channel,raw.policy))==targets
    assert len(raw)==len(keys)*len(targets)
    df=raw.merge(keys,on=['seed','src','dst'],validate='many_to_one')
    assert len(df)==len(raw)
    assert (df.sent==12).all() and (df.src!=df.dst).all()
    assert df.groupby(['seed','channel']).masks.nunique().max()==1
    masks=df.pivot_table(index='seed',columns='channel',values='masks')
    assert (masks.clean==0).all() and (masks.p10<=masks.p25).all()
    assert (masks.p25==masks.soft).all() and (masks.p25<=masks.switch).all()
    assert (df.total_j>=IDLE-1e-7).all() and (df.warm_j<df.total_j).all()
    assert ((df.frames>=df.data_frames+df.ack_frames)&(df.tx_s>0)).all()
    d=df[DELAY].to_numpy()
    assert (d>=0).all() and ((d>0).sum(1)==df.delivered).all()
    assert (d <= (1e6-60000*np.arange(12))*1000).all()
    custom=df[~df.policy.isin(['aodv','olsr'])]
    assert (custom.acked+custom.drops==custom.attempts).all()
    assert (custom.attempts+custom.broadcasts==custom.data_frames).all()
    assert (custom.hello>0).all() and (custom.cancelled+custom.winners<=custom.contenders).all()
    assert (custom[HOPS].to_numpy()>0).sum()==custom.delivered.sum()
    assert custom[HOPS].to_numpy().max()<=16
    assert (custom.groupby('seed').hello.nunique()==1).all()
    for t in [4,6,8,10,15,25,50,100]:
        df[f'ok{t}']=((d>0)&(d<=t*1e6)).sum(1)
    df['active_mj']=(df.total_j-IDLE)*1000
    df['last_j']=df.total_j-df.warm_j
    return df

def stats(df):
    sent=df.sent.sum()
    total=df.total_j.sum()
    delivered=df.delivered.sum()
    timely=df.ok8.sum()
    d=df[DELAY].to_numpy()
    ms=d[d>0]/1e6
    hops=df[HOPS].to_numpy()
    def div(a,b):return a/b if b else np.nan
    result=dict(topologies=len(df),sent=sent,received=delivered,timely=timely,
        pdr=100*delivered/sent,**{f'ddr{t}':100*df[f'ok{t}'].sum()/sent for t in [4,6,8,10,15,25,50,100]},
        delay_ms=ms.mean() if len(ms) else np.nan,p95_ms=np.quantile(ms,.95) if len(ms) else np.nan,
        hops=hops[hops>0].mean() if (hops>0).any() else np.nan,
        goodput_kbps=4.096*delivered/len(df),timely_kbps=4.096*timely/len(df),
        joules=total/len(df),last_j=df.last_j.mean(),above_idle_mj=df.active_mj.mean(),
        j_delivered=div(total,delivered),j_timely=div(total,timely),
        increment_mj_timely=div(df.active_mj.sum(),timely),
        tx_ms_per_packet=1000*df.tx_s.sum()/sent,air_bytes_per_packet=df.air_bytes.sum()/sent,
        tx_ms_timely=div(1000*df.tx_s.sum(),timely),dupes_per100=100*df.duplicates.sum()/sent,
        data_frames_per_packet=df.data_frames.sum()/sent,first_ddr=100*(df.d0.between(1,8000000)).mean(),
        later_ddr=100*(timely-df.d0.between(1,8000000).sum())/(sent-len(df)))
    for col in ['attempts','changes','drops','backtracks','blind_first','broadcasts','contenders',
                'winners','cancelled','exhausted','noexit','ttl']:
        result[col+'_per100']=100*df[col].sum()/sent if df.hello.sum() else np.nan
    return result

def group(df,by):
    return pd.DataFrame([{**dict(zip(by,k)),**stats(g)} for k,g in df.groupby(by)])

def resamples(keys):
    rng=np.random.default_rng(39172)
    keys=keys.sort_values('seed').reset_index(drop=True)
    strata=keys.groupby(['pop','family','speed']).indices
    counts=np.empty((B,len(keys)),np.int16)
    for ids in strata.values():
        counts[:,ids]=rng.multinomial(len(ids),np.full(len(ids),1./len(ids)),size=B)
    return counts.astype(float)/len(keys)

def paired(df,keys,subject='rescue'):
    wt=resamples(keys)
    rows=[]
    for channel in CHANNELS:
        part=df[df.channel==channel].sort_values('seed')
        blocks={p:g.set_index('seed') for p,g in part.groupby('policy')}
        x=blocks[subject]
        for name,y in blocks.items():
            if name==subject:continue
            assert x.index.equals(y.index)
            differences=pd.DataFrame(dict(ddr8_pp=(x.ok8-y.ok8)/.12,pdr_pp=(x.delivered-y.delivered)/.12,
                ddr25_pp=(x.ok25-y.ok25)/.12,extra_frames=(x.data_frames-y.data_frames)/12,
                extra_dupes100=(x.duplicates-y.duplicates)/.12,tx_ms=(x.tx_s-y.tx_s)*1000/12,
                total_mj=(x.total_j-y.total_j)*1000,increment_mj=x.active_mj-y.active_mj))
            means=differences.mean()
            draws=pd.DataFrame(wt@differences.to_numpy(),columns=differences.columns)
            for label,col in [('j_timely_pct','total_j'),('active_timely_pct','active_mj')]:
                def ratio(a,b,c,d):return 100*((a*d)/(b*c)-1)
                means[label]=ratio(x[col].mean(),x.ok8.mean(),y[col].mean(),y.ok8.mean())
                draws[label]=ratio(wt@x[col],wt@x.ok8,wt@y[col],wt@y.ok8)
            for metric,delta in means.items():
                primary=subject=='rescue' and metric=='ddr8_pp' and name=='redirect' and channel!='soft'
                q=.025/(4 if primary else 1)
                low,high=np.quantile(draws[metric],[q,1-q])
                threshold=-1 if primary and channel=='clean' else 0
                rows.append(dict(channel=channel,reference=name,metric=metric,difference=delta,low=low,high=high,
                                 coverage=1-2*q,primary=primary,
                                 decision=('met' if low>threshold else 'not_met') if primary else '',
                                 win_keys=int((x.ok8>y.ok8).sum()),loss_keys=int((x.ok8<y.ok8).sum())))
    return pd.DataFrame(rows)

def archive(source):
    OUT.mkdir(parents=True,exist_ok=True)
    for part,name in [('test','test'),('dev','dev-final'),('wide','wide')]:
        if part!='wide':
            (OUT/f'{part}_keys.csv').write_bytes((source/part/'keys.csv').read_bytes())
        with gzip.GzipFile(filename=str(OUT/f'{part}.csv.gz'),mode='wb',mtime=0) as f:
            f.write((source/f'{name}.csv').read_bytes())
    (OUT/'extra_keys.csv').write_bytes((source/'check'/'keys.csv').read_bytes())
    with gzip.GzipFile(filename=str(OUT/'extra.csv.gz'),mode='wb',mtime=0) as f:
        f.write((source/'extra.csv').read_bytes())

def output(df,name):
    df.to_csv(OUT/name,lineterminator='\n',index=False,float_format='%.9g')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    a=p.parse_args()
    if a.source: archive(a.source)
    dev=pd.read_csv(OUT/'dev_keys.csv')
    keys=pd.read_csv(OUT/'test_keys.csv')
    assert not set(dev.key)&set(keys.key)
    assert sha(OUT/'test_keys.csv')=='cdc515e6a2cb11cb3d580563ccd8128d603b24ae9dd8b33c430b872a3991e85a'
    pilot=validate(pd.read_csv(OUT/'dev.csv.gz'),dev,4)
    df=validate(pd.concat([pd.read_csv(OUT/f'{x}.csv.gz') for x in ('test','wide')],ignore_index=True),keys,48,True)
    output(group(pilot,['channel','policy']),'development.csv')
    metrics=group(df,['channel','policy'])
    output(metrics,'metrics.csv')
    output(group(df,['channel','policy','pop','family','speed']),'cells.csv')
    output(group(df,['channel','policy','pop']),'populations.csv')
    intervals=paired(df,keys)
    output(intervals,'intervals.csv')
    more=pd.read_csv(OUT/'extra_keys.csv')
    assert not (set(more.key)&(set(dev.key)|set(keys.key)))
    assert sha(OUT/'extra_keys.csv')=='438c5b31f75a32c1e572cc44a1e3b16c781fc098c8f6f610dde5901f5ee69fec'
    extra=validate(pd.read_csv(OUT/'extra.csv.gz'),more,24,policies=EXTRA)
    ext=group(extra,['channel','policy'])
    output(ext,'extra_metrics.csv')
    output(paired(extra,more,'adaptive'),'extra_intervals.csv')
    print('Independent follow-up')
    print(ext.pivot(index='policy',columns='channel',values='ddr8').round(2))
    print('Primary comparison')
    print(metrics.pivot(index='policy',columns='channel',values='ddr8').round(2))
    print(intervals[intervals.primary].to_string(index=False))
    manifest={'ns3':'3.46-2 Ubuntu 26.04 amd64','compiler':'g++ 15.2.0 -std=c++20 -O2',
        'base_commit':'fb7fa47c223862d2ac9e94b9874913ee20a448ab',
        'base_binary_sha256':'1cf9aa5179e68fa92f1e6b2df6eeb0fead8ad5d64f38091f3a387d22b4235366',
        'extra_binary_sha256':'8529ab2ba1a8efd33313108b2fbc084393a607aa290baf15bb412574d328b825',
        'extra_runs':len(extra),'extra_injections':int(extra.sent.sum()),
        'checkpoint_concat_sha256':'81dd3abf49d85dc5c837f08c72f5311d81955524c05d55e94491b4ff6f7d41d0',
        'runs':len(df),'injections':int(df.sent.sum()),'bootstrap_draws':B,'sha256':{}}
    src=Path('implementations/echo_ns3')
    files=[*OUT.glob('*.csv*'),OUT/'PLAN.md',OUT/'base_manifest.json',*src.glob('*.cc'),*src.glob('*.h'),*src.glob('*.py'),
           Path('implementations/onward/mobility.py'),*Path('review/EchoEnergy/models').glob('cdf_*.npz')]
    manifest['sha256']={f.as_posix():sha(f) for f in sorted(files) if f.name not in ['figures.py','report.py']}
    (OUT/'manifest.json').write_bytes((json.dumps(manifest,indent=2)+'\n').encode())
if __name__=='__main__':
    main()
