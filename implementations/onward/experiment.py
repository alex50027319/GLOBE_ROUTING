"""Run matched packet-forwarding experiments from an explicit key manifest."""
from __future__ import annotations
import argparse, csv, gzip, json, platform, subprocess, time
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import numpy as np

from .routing import ARMS,run_episode
from .world import Config,World

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
KEYS=ROOT/'review/Onward_Study/planned_keys.csv.gz'
OUT=ROOT/'review/Onward_Pilot'
def keys(split,limit=0):
    with gzip.open(KEYS,'rt',encoding='utf8') as f:
        rows=[r for r in csv.DictReader(f) if r['split']==split and
              (not limit or int(r['replicate'])<limit)]
    ids=[r['key128'] for r in rows]
    if not rows or len(set(ids))!=len(ids):
        raise ValueError('invalid key source')
    return rows

def episode_set(row,config,arms):
    w=World(row,config)
    return [dict(row,**run_episode(w,arm)) for arm in arms]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def provenance():
    src={p.name:digest(p) for p in sorted(HERE.glob('*.py'))}
    return dict(python=platform.python_version(),numpy=np.__version__,sources=src,
                keys_sha256=digest(KEYS),repository_base=subprocess.check_output(
                ['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())

def execute(rows,fn,jobs,path,settings,initializer=None,initargs=()):
    before=provenance()
    path.parent.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    written=0
    temp=path.with_suffix('.part')
    with gzip.open(temp,'wt',newline='',encoding='utf8') as f, ProcessPoolExecutor(
            jobs,initializer=initializer,initargs=initargs) as pool:
        for i,batch in enumerate(pool.map(fn,rows,chunksize=8)):
            if not i:
                writer=csv.DictWriter(f,fieldnames=list(batch[0]))
                writer.writeheader()
            writer.writerows(batch)
            written+=len(batch)
            if (i+1)%1000==0: print('keys',i+1,flush=True)
    after=provenance()
    for name in ('world.py','routing.py','mobility.py','policy.py','experiment.py'):
        if before['sources'][name]!=after['sources'][name]:
            raise RuntimeError(f'implementation changed during run: {name}')
    temp.replace(path)
    record={**before,'rows':written,'nkeys':len(rows),'seconds':round(time.perf_counter()-started,3),
            'config':settings,'output':path.name,'sha256':digest(path)}
    path.with_suffix('.json').write_text(json.dumps(record,indent=2),encoding='utf8')
    print(path,written,record['seconds'],flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--split',choices=('dev','sizing','confirm'),required=True)
    p.add_argument('--limit',type=int,default=0,help='per-stratum cap, for a smoke test')
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arq',type=int,default=3)
    p.add_argument('--noise',type=float,default=0)
    p.add_argument('--hello-loss',type=float,default=.10)
    p.add_argument('--tau',type=float,default=.05)
    p.add_argument('--period',type=float,default=.5)
    p.add_argument('--arms',nargs='+',default=list(ARMS))
    a=p.parse_args()
    cfg=Config(arq=a.arq,noise_m=a.noise,hello_loss=a.hello_loss,tau=a.tau,period=a.period)
    rows=keys(a.split,a.limit)
    execute(rows,partial(episode_set,config=cfg,arms=a.arms),a.jobs,a.out,
            dict(**asdict(cfg),arms=a.arms,split=a.split,per_stratum_limit=a.limit))

if __name__=='__main__':
    main()
