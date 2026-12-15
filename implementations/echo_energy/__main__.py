"""Run one tuned packet and compare it with the exact archived case."""
import argparse
import csv
import gzip
import json
import math
from .core import OUT, D, SEEDS, split_rows, Meter, Tuned, load_model, forward
from .evaluate import check

def replay(index=0,deadline=25,seed=42):
    check()
    rows=list(split_rows('test'))
    if not 0<=index<len(rows) or deadline not in D or seed not in SEEDS:
        raise ValueError('Index, deadline or seed is outside this experiment.')
    row=rows[index]
    cfg=json.loads((OUT/'selection.json').read_text())
    model=load_model(OUT/f'models/cdf_1_{seed}.npz')
    w=Meter(row)
    w.profile=tuple(cfg['profile'])
    r=forward(w,Tuned(model,deadline,cfg['setting'],{}))
    current=dict(**row,seed=seed,deadline=deadline,**{k:r[k] for k in
        ('route','attempts','delivered','elapsed_ms','terminal_reason','hops','tx_total_bytes',
         'air_mj','constant_mj','control_mj','byte_m2')})
    with gzip.open(OUT/'trials.csv.gz','rt',encoding='utf8') as f:
        old=next(r for r in csv.DictReader(f) if r['key128']==row['key128']
              and int(r['hello'])==row['hello'] and r['view']=='expanded' and r['method']=='tuned'
              and int(r['deadline'])==deadline and int(r['seed'])==seed)
    for field in ('route','attempts','delivered','elapsed_ms','terminal_reason','hops','tx_total_bytes'):
        if str(current[field])!=old[field]:raise AssertionError(field)
    for field in ('air_mj','constant_mj','control_mj','byte_m2'):
        if not math.isclose(float(current[field]),float(old[field]),abs_tol=1e-8):
            raise AssertionError(field)
    current['verified']=True
    current['on_time']=bool(current['delivered'] and current['elapsed_ms']<=deadline)
    return current

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--seed',type=int,default=42,choices=SEEDS)
    p.add_argument('--deadline',type=int,default=25,choices=D)
    print(json.dumps(replay(**vars(p.parse_args())),indent=2))
