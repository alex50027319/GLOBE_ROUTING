"""A separate evaluation after selecting MC-1 from the primary comparison."""
from pathlib import Path
import argparse
import csv
import hashlib
OUT=Path('review/EchoRL')
from .build import build

def keys(root):
    import numpy as np
    from implementations.onward.mobility import make_trace
    from .prepare import sha
    rows=[]
    for i in range(256):
        key=hashlib.sha256(f'echo-mc-confirm|{i}'.encode()).hexdigest()[:32]
        pop=['ordinary','bottleneck'][i//4%2]
        family='AB'[i//2%2]
        speed=[10,30][i%2]
        p,_,src,dst=make_trace(key,pop,family,speed)
        seed=540000+i
        path=root/str(seed)
        with path.open('w',newline='\n') as f:
            f.write(f'{src} {dst} {seed}\n')
            np.savetxt(f,p.reshape(-1,3),fmt='%.12g')
        rows.append(dict(seed=seed,key=key,pop=pop,family=family,speed=speed,rep=i//8,
                         src=src,dst=dst,trace_sha256=sha(path)))
    with (root/'confirm_keys.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def short(dest):
    build(dest)
    code=dest.read_text()
    marker='        contenders++;'
    assert code.count(marker)==1
    dest.write_bytes(code.replace(marker,'        timer=120+(timer-120)/4;\n'+marker).encode())

def analyze(root):
    import pandas as pd
    import numpy as np
    from .select_model import archive,checked,read,save,HARD
    from implementations.echo_ns3.analyze import stats,resamples,group
    if root:
        (OUT/'confirm_keys.csv').write_bytes((root/'traces/confirm_keys.csv').read_bytes())
        for tag in ['confirm','short']:archive(root,tag)
    table=pd.concat([read('confirm'),read('short')],ignore_index=True)
    df,k=checked(table,'confirm',32,['adaptive','light','fast','q1','short','rapid'])
    save(group(df,['channel','policy']),'confirm_metrics.csv')
    a=df[df.channel.isin(HARD)]
    save(pd.DataFrame([dict(policy=p,**stats(b),runs=len(b)) for p,b in a.groupby('policy')])
         .assign(topologies=len(k)),'confirm_asymmetric.csv')
    ws=resamples(k)
    out=[]
    for x,y in [('q1','adaptive'),('q1','light'),('q1','fast'),('short','q1'),('short','rapid')]:
        pair=[a[a.policy==s].groupby('seed').sum(numeric_only=True) for s in (x,y)]
        u,v=pair
        assert u.index.equals(v.index) and (u.sent==36).all() and (v.sent==36).all()
        for metric,z in [('ddr8_pp',(u.ok8-v.ok8)/.36),('pdr_pp',(u.delivered-v.delivered)/.36),
                         ('tx_ms',1000*(u.tx_s-v.tx_s)/36),('dupes100',(u.duplicates-v.duplicates)/.36)]:
            q=.005 if metric=='ddr8_pp' else .025
            lo,hi=np.quantile(ws@z,[q,1-q])
            out.append(dict(subject=x,reference=y,metric=metric,estimate=z.mean(),lo=lo,hi=hi,
                            coverage=1-2*q,win=int((z>0).sum()),loss=int((z<0).sum())))
    save(pd.DataFrame(out),'confirm_intervals.csv')
    # Post-hoc contrasts are not included in the five pre-specified tests.
    other=[]
    for p in ['adaptive','fast','rapid']:
        for ch in ['asymmetric','clean','p10','p25','switch','soft']:
            part=a if ch=='asymmetric' else df[df.channel==ch]
            x=part.groupby(['seed','policy']).ok8.sum().unstack()
            assert (x.index==k.seed.sort_values().to_numpy()).all()
            z=(x['short']-x[p])*100/(36 if ch=='asymmetric' else 12)
            lo,hi=np.quantile(ws@z,[.025,.975])
            other.append(dict(subject='short',reference=p,channel=ch,estimate=z.mean(),
                              lo=lo,hi=hi,coverage=.95,exploratory=True))
    save(pd.DataFrame(other),'confirm_exploratory.csv')
    print(pd.DataFrame(out).query("metric=='ddr8_pp'").to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['keys','short','analyze'])
    p.add_argument('path',type=Path,nargs='?')
    a=p.parse_args()
    {'keys':keys,'short':short,'analyze':analyze}[a.action](a.path)
