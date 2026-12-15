"""Freeze the 8-cell development grid before opening test results."""
from pathlib import Path
import gzip
import sys
import json
import pandas as pd
import numpy as np
from .prepare import OUT, FIXED, sha
from .fit import archive
from implementations.echo_rl.simulate import FIELDS

def read(name):
    df=pd.read_csv(OUT/(name+'.csv.gz'))
    assert list(df)==FIELDS and not df.isna().any().any()
    return df

def save(df,name):
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.10g',lineterminator='\n')

def select(source=None):
    groups=dict(base=['adaptive','fast'],old=['short'],scout=['r2','r3','w2','w3'],
        grid=[f'b{b}m{x}' for b in (2,3) for x in ('00','04','10','18')])
    ids=pd.read_csv(OUT/'dev_keys.csv').seed
    rows=[]
    for name,policies in groups.items():
        if source:archive(source,name+'.csv')
        df=read(name)
        idx=pd.MultiIndex.from_product([ids,FIXED,policies])
        actual=pd.MultiIndex.from_frame(df[['seed','channel','policy']])
        assert len(idx)==len(df) and actual.is_unique and actual.isin(idx).all()
        for p,block in df.groupby('policy'):
            ds=block[[f'd{i}' for i in range(12)]].to_numpy()
            mask=(ds>0)&(ds<=8e6)
            ddr=100*mask.mean()
            pdr=100*(ds>0).mean()
            cost=block.data_frames.mean()/12
            dup=block.duplicates.mean()/.12
            assert block.budget.nunique()==1
            rows.append(dict(label=p,group=name,budget=int(block.budget.iloc[0]),
                margin=int(p[-2:])/100 if name=='grid' else None,
                p10=100*mask[block.channel=='p10'].mean(),p25=100*mask[block.channel=='p25'].mean(),
                ddr=ddr,pdr=pdr,frames=cost,dup100=dup,score=ddr+.30*pdr-.6*cost-.03*dup))
    ranking=pd.DataFrame(rows).sort_values(['score','budget','margin'],ascending=[False,True,False])
    save(ranking,'development')
    print(ranking.round(4).to_string(index=False))
    best=ranking[ranking.group=='grid'].iloc[0]
    b=int(best.budget)
    spec=dict(budget=b,margin=best.margin,label=best.label,arms=[
        f'learn/mc/{b}/new.dat/{best.margin}',f'rule/rule/{b}/-/0',f'warm/mc/{b}/old.dat/{best.margin}',
        f'one/mc/1/new.dat/{best.margin}'],switch=['sg/sg/1/switch.dat/0',f'sgplus/sgplus/{b}/switch.dat/0'])
    spec['hashes']={p.as_posix():sha(p) for p in [OUT/'PLAN.md',OUT/'development.csv',OUT/'models/new.dat',
                    *sorted(OUT.glob('*_keys.csv')),Path('implementations/flare/fit.py'),Path(__file__).parent.relative_to(Path.cwd())/'select.py']}
    path=OUT/'selected.json'
    if path.exists() and json.loads(path.read_text())!=spec:raise ValueError('frozen selection changed')
    path.write_bytes((json.dumps(spec,indent=2)+'\n').encode())

if __name__=='__main__':select(Path(sys.argv[1]) if len(sys.argv)>1 else None)
