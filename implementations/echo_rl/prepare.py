"""New terrain keys, independent of every previous Echo run."""
import csv
import hashlib
from pathlib import Path
from itertools import product
import sys
import numpy as np
from implementations.echo_ns3.prepare import sha, SEEDS
from implementations.onward.mobility import make_trace

COUNTS={'train':96,'dev':10,'test':32}
OFFSETS={'train':510000,'dev':520000,'test':530000}
OUT=Path('review/EchoRL')

def export(root):
    root.mkdir(parents=True,exist_ok=True)
    weights=[]
    for seed in SEEDS:
        with np.load(f'review/EchoEnergy/models/cdf_1_{seed}.npz') as f:
            weights.extend(f[f'p{i}'].astype('<f4').tobytes() for i in range(8))
    (root/'weights').write_bytes(b''.join(weights))
    assert sha(root/'weights')=='81dd3abf49d85dc5c837f08c72f5311d81955524c05d55e94491b4ff6f7d41d0'
    for part,n in COUNTS.items():
        rows=[]
        for j,(rep,pop,fam,speed) in enumerate(product(range(n),['ordinary','bottleneck'],'AB',[10,30])):
            key=hashlib.sha256(f'echo-ns3-mc-v1|{part}|{j}'.encode()).hexdigest()[:32]
            p,_,src,dst=make_trace(key,pop,fam,speed)
            seed=OFFSETS[part]+j
            path=root/str(seed)
            with path.open('w',newline='\n') as f:
                f.write(f'{src} {dst} {seed}\n')
                np.savetxt(f,p.reshape(-1,3),fmt='%.12g')
            rows.append(dict(seed=seed,key=key,pop=pop,family=fam,speed=speed,rep=rep,
                             src=src,dst=dst,trace_sha256=sha(path)))
        with (root/f'{part}_keys.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(part,len(rows),sha(root/f'{part}_keys.csv'))

if __name__=='__main__':export(Path(sys.argv[1]))
