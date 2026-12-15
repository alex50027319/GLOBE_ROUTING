"""Validation-only checkpoint and action-margin selection."""
import argparse
import gzip
import json
from pathlib import Path
import pandas as pd
from .prepare import OUT,sha
from .simulate import FIELDS,EXTRAS
from implementations.echo_ns3.analyze import validate, group
from implementations.echo_ns3.run import COLUMNS
HARD=['p10','p25','switch']

def archive(root,tag):
    path=OUT/f'{tag}.csv.gz'
    with gzip.GzipFile(str(path),'wb',mtime=0) as f:f.write((root/(tag+'.csv')).read_bytes())

def read(tag):
    x=pd.read_csv(OUT/(tag+'.csv.gz'))
    assert list(x)==FIELDS
    return x

def checked(raw,split,n,policies):
    assert list(raw)==FIELDS and raw[EXTRAS].notna().all().all()
    keys=pd.read_csv(OUT/(split+'_keys.csv'))
    assert ((raw.swapped+raw.casts<=raw.decisions)&(raw.changed<=raw.decisions)).all()
    assert len(policies)==len(set(policies))
    df=validate(raw[COLUMNS],keys,n,policies=policies)
    return df.merge(raw[['seed','channel','policy',*EXTRAS]],on=['seed','channel','policy'],
                    validate='one_to_one'),keys

def save(df,file):
    df.to_csv(OUT/file,index=False,float_format='%.10g',lineterminator='\n')

def command(row,alias,alg='mc'):
    return f'{alias}/{alg}/{row.budget}/q{row.stage}.dat/{row.margin}'

def choose(root=None):
    if root:
        for i in (1,2):archive(root,f'valid{i}')
        for part in ['train','dev','test']:
            (OUT/(part+'_keys.csv')).write_bytes((root/'traces'/(part+'_keys.csv')).read_bytes())
    names=[f's{s}b{b}m{m}' for s in [1,2] for b in [1,2] for m in [0,4,10]]
    df,keys=checked(pd.concat([read('valid1'),read('valid2')],ignore_index=True),'dev',10,names)
    save(group(df,['policy','channel']),'dev_metrics.csv')
    rows=[]
    for label,x in df.groupby('policy'):
        s=int(label[1]);b=int(label[3]);margin=int(label[5:])/100
        assert (x.budget==b).all()
        sub=x[x.channel.isin(HARD)]
        ddr=100*sub.ok8.sum()/sub.sent.sum()
        frames=sub.data_frames.sum()/sub.sent.sum()
        dup=100*sub.duplicates.sum()/sub.sent.sum()
        rows.append(dict(label=label,stage=s,budget=b,margin=margin,ddr=ddr,frames=frames,
                         dup100=dup,score=ddr-.4*frames-.018*dup))
    ranking=pd.DataFrame(rows).sort_values(['score','label'],ascending=[False,True])
    save(ranking,'selection.csv')
    print(ranking.round(4).to_string(index=False))
    choices=list(ranking.drop_duplicates('budget').itertuples())
    arms=[command(r,'q'+str(r.budget)) for r in choices]
    arms+=[command(choices[0],'mode','mode'),command(choices[0],'rank','rank')]
    info=dict(selected='q'+str(choices[0].budget),arms=arms,
              hashes={f.name:sha(f) for f in [OUT/'PLAN.md',OUT/'selection.csv',OUT/'dev_keys.csv',
                       OUT/'test_keys.csv',OUT/'train_keys.csv',OUT/'models/q1.dat',OUT/'models/q2.dat',
                       Path('implementations/echo_rl/control.h'),Path('implementations/echo_rl/build.py')]})
    path=OUT/'selected.json'
    if path.exists() and info!=json.loads(path.read_text()):
        raise ValueError('validation decision changed')
    path.write_bytes((json.dumps(info,indent=2)+'\n').encode())
    print(' '.join(arms))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    choose(p.parse_args().source)
