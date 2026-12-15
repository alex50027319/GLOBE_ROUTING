"""Post-hoc test of the learned Q term, with all other Evo proxy settings fixed."""
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import pandas as pd
from .external import *
from .shared import *

def probe(args):
    out,seed=args
    model=build('evo',seed,'cpu')
    records=json.loads((out/f'evo_{seed}.json').read_text())
    model.q_table=defaultdict(float,{(tuple(k),tuple(a)):q for k,a,q in records})
    src=pd.read_csv(out/f'external_{seed}.csv.gz')
    ref=src[src.policy=='evo'].set_index(['key128','hello'])
    rows=[]
    for i,row in enumerate(testing(100)):
        w=simulate(row)
        for alpha in ([1.,.1,0.] if seed==SEEDS[0] else [1.,.1]):
            model.reset(seed+i)
            # Dividing the score by a positive alpha leaves greedy argmax unchanged.
            model.link_state_weight=1/alpha if alpha else 1.
            if not alpha:
                old=model.q_table
                model.q_table=defaultdict(float)
            r=run_episode(w,base('evo'),ranker=Adapt(model,'evo'))
            if not alpha: model.q_table=old
            if alpha==1:
                z=ref.loc[(row['key128'],row['hello'])]
                assert z.route==r['route'] and r['delivered']==z.delivered and r['elapsed_ms']==z.elapsed_ms
            rows.append(dict(**row,seed=seed,alpha=alpha,pdr=r['delivered']*100,
                      ddr=100*np.mean([int(r['delivered'] and r['elapsed_ms']<=d) for d in D]),
                      no_exit=100*int(r['terminal_reason']=='no_exit'),attempts=r['attempts']))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=3)
    a=p.parse_args()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows=[r for batch in pool.map(probe,[(a.out,s) for s in SEEDS]) for r in batch]
    df=pd.DataFrame(rows)
    df.to_csv(a.out/'evo_diagnostic.csv.gz',index=False)
    tab=df.groupby(['alpha','population'])[['pdr','ddr','no_exit','attempts']].mean()
    tab.to_csv(a.out/'evo_diagnostic_summary.csv')
    print(tab)
