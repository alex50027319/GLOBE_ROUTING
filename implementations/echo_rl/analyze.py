"""Aggregate fixed-key measurements. The analysis unit is a complete terrain."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from .select_model import OUT,HARD,archive,checked,read,save,sha
from .prepare import COUNTS
from implementations.echo_ns3.analyze import group,paired,resamples,stats
from implementations.echo_ns3.run import CHANNELS
BASE=['expanded','mutual','redirect','adaptive','light','fast','aodv','olsr','two','early']
ARMS=BASE+['q1','q2','mode','rank']

def training_stats():
    rows=[]
    from .fit import load_raw,data
    for stage in [1,2]:
        raw=load_raw(f'round{stage}')
        x,r,m=data(raw)
        factual=read(f'round{stage}')
        # Match the original branch packet by packet to the unbranched event log.
        ids=pd.MultiIndex.from_arrays([raw[:,0].astype(int),np.array(CHANNELS)[raw[:,1].astype(int)]])
        delays=factual.set_index(['seed','channel']).loc[ids,[f'd{i}' for i in range(12)]].to_numpy()/1e6
        ticks=raw[:,147:156:3]
        chosen=raw[:,158].astype(int)
        idx=np.arange(len(raw))
        np.testing.assert_allclose(ticks[idx,chosen],delays[idx,raw[:,156].astype(int)],atol=3.e-6)
        assert (raw[:,2]==factual.set_index(['seed','channel']).loc[ids,'budget'].to_numpy()).all()
        timely=(ticks>0)&(ticks<=8)
        diff=np.any(timely,axis=1)&np.any((~timely)&(m==1),axis=1)
        rows.append(dict(stage=stage,rollins=len(factual),states=len(x),returns=int(m.sum()),
                         changed_outcome=int(diff.sum()),observed_keys=len(set(raw[:,0])),
                         parent_frames=int(factual.data_frames.sum()),parent_changes=int(factual.changed.sum())))
    return pd.DataFrame(rows)

def checks():
    old=Path('review/EchoNS3')
    sets=[pd.read_csv(p).key for p in old.glob('*_keys.csv')]
    sets.extend(pd.read_csv(OUT/f'{part}_keys.csv').key for part in [*COUNTS,'confirm'])
    ids=pd.concat(sets)
    assert ids.is_unique
    chosen=json.loads((OUT/'selected.json').read_text())
    for file,h in chosen['hashes'].items():
        f=next(q/file for q in (OUT,OUT/'models',Path('implementations/echo_rl')) if (q/file).is_file())
        assert sha(f)==h
    return chosen['selected']

def aggregate(df,keys,method):
    ref='light' if method=='q1' else 'two'
    ws=resamples(keys)
    # Per-key packet mass is equal across channels. Group before resampling.
    g=df[df.channel.isin(HARD)]
    rows=[]
    for name,block in g.groupby('policy'):
        r=stats(block)
        r.update(policy=name,topologies=block.seed.nunique(),runs=len(block),
                 changed_pct=100*block.changed.sum()/max(1,block.decisions.sum()),
                 alternate_pct=100*block.swapped.sum()/max(1,block.decisions.sum()))
        rows.append(r)
    save(pd.DataFrame(rows),'asymmetric.csv')
    out=[]
    for left,right in [(method,'adaptive'),(method,ref),('q1','light'),('q2','early'),
                       (method,'fast'),(method,'mode'),(method,'rank'),('q1','adaptive'),('q2','q1')]:
        a,b=[g[g.policy==s].groupby('seed',sort=True).sum(numeric_only=True) for s in (left,right)]
        assert a.index.equals(b.index) and (a.sent==36).all() and (b.sent==36).all()
        for metric,vals in [('ddr8_pp',(a.ok8-b.ok8)/.36),('pdr_pp',(a.delivered-b.delivered)/.36),
                            ('dupes100',(a.duplicates-b.duplicates)/.36),('frames',(a.data_frames-b.data_frames)/36),
                            ('tx_ms',1000*(a.tx_s-b.tx_s)/36),('total_mj',1000*(a.total_j-b.total_j)/3)]:
            primary=metric=='ddr8_pp' and len(out)<4*6
            q=.025/(4 if primary else 1)
            lo,hi=np.quantile(ws@vals,[q,1-q])
            out.append(dict(subject=left,reference=right,metric=metric,primary=primary,coverage=1-2*q,
                            estimate=vals.mean(),lo=lo,hi=hi,positive_keys=int((vals>0).sum()),
                            negative_keys=int((vals<0).sum())))
    save(pd.DataFrame(out),'paired_hard.csv')
    print(pd.DataFrame(out).query('primary').to_string(index=False))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path)
    args=parser.parse_args()
    if args.source:
        for tag in ['reference','learned','controls']:archive(args.source,tag)
    from .followup import analyze as followup
    followup(args.source)
    selected=checks()
    save(training_stats(),'rollouts.csv')
    sub,keys=checked(pd.concat([read('reference'),read('learned')],ignore_index=True),'test',32,ARMS)
    controls,_=checked(read('controls'),'dev',10,['adaptive','fast','light','two','early'])
    save(group(controls,['channel','policy']),'dev_controls.csv')
    mt=group(sub,['channel','policy'])
    save(mt,'metrics.csv')
    save(group(sub,['channel','policy','pop','family','speed']),'cells.csv')
    save(group(sub,['channel','policy','pop']),'populations.csv')
    print(mt.pivot(index='policy',columns='channel',values='ddr8').round(2))
    save(paired(sub,keys,selected),'by_channel.csv')
    aggregate(sub,keys,selected)
    hashes={p.as_posix():sha(p) for p in sorted([*OUT.glob('*.gz'),*OUT.glob('*.csv'),*OUT.glob('models/*'),
             OUT/'PLAN.md',OUT/'FOLLOWUP.md',OUT/'selected.json',*Path('implementations/echo_rl').glob('*.h'),
             *Path('implementations/echo_rl').glob('*.py'),Path('implementations/echo_rl/build.sh'),Path('implementations/echo_rl/reproduce.sh'),
             *Path('review/EchoEnergy/models').glob('cdf_1_*.npz'),
             *[Path('implementations/echo_ns3')/f for f in ['prepare.py','run.py','analyze.py']],
             Path('implementations/echo_ns3/policy.h'),Path('implementations/echo_ns3/experiment.cc'),
             Path('implementations/onward/mobility.py')]) if p.name not in ['report.py','figures.py']}
    # Reference platform for this release. Rebuilds can differ in ELF build IDs.
    info=dict(ns3='3.46-2',compiler='g++ 15.2.0 -O2',runs=len(sub),injections=int(sub.sent.sum()),
              reference_short_binary_sha256='651b5937af6822dea95bc63e836511591441f18d3aa34f62036a17f09472c0bc',confirm_runs=7680,confirm_injections=92160,selected=selected,reference_sim_sha256='f6181f0dc29e760a04293fe7284bb929f00cc24259e11f1fb1353b3aa81fa37a',sha256=hashes)
    (OUT/'manifest.json').write_bytes((json.dumps(info,indent=2)+'\n').encode())
if __name__=='__main__':main()
