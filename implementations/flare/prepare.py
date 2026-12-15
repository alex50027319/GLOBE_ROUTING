"""Paired trajectories, made locally from a disjoint seed namespace."""
import csv
import hashlib
from pathlib import Path
import sys
import numpy as np
from implementations.onward.mobility import make_trace
from implementations.echo_ns3.prepare import sha, SEEDS
from implementations.echo_rl.prepare import OUT as LEGACY

OUT=Path('review/Flare')
SIZES={'train':640,'dev':128,'test':640}
OFFSETS=dict(train=610000,dev=620000,test=630000)
FIXED=['p10','p25']
CHANNELS=['clean','p10','p25','switch','soft']

def prepare(base):
    root=base/'traces'
    root.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    arrays=[]
    for seed in SEEDS:
        with np.load(f'review/EchoEnergy/models/cdf_1_{seed}.npz') as f:
            arrays.extend(f[f'p{i}'].astype('<f4').tobytes() for i in range(8))
    (root/'weights').write_bytes(b''.join(arrays))
    assert sha(root/'weights')=='81dd3abf49d85dc5c837f08c72f5311d81955524c05d55e94491b4ff6f7d41d0'
    (base/'old.dat').write_bytes((LEGACY/'models/q1.dat').read_bytes())
    keys=set()
    for folder in ['EchoNS3','EchoRL']:
        for x in Path('review',folder).glob('*_keys.csv'):
            with x.open() as f:
                keys.update(row['key'] for row in csv.DictReader(f))
    for split,count in SIZES.items():
        rows=[]
        for i in range(count):
            key=hashlib.sha256(f'flare-ns3-v1|{split}|{i}'.encode()).hexdigest()[:32]
            assert key not in keys
            keys.add(key)
            pop=['ordinary','bottleneck'][i//4%2]
            family='AB'[i//2%2]
            speed=[10,30][i%2]
            p,_,src,dst=make_trace(key,pop,family,speed)
            seed=OFFSETS[split]+i
            path=root/str(seed)
            with path.open('w',newline='\n') as f:
                f.write(f'{src} {dst} {seed}\n')
                np.savetxt(f,p.reshape(-1,3),fmt='%.12g')
            rows.append(dict(seed=seed,key=key,pop=pop,family=family,speed=speed,rep=i//8,
                             src=src,dst=dst,trace_sha256=sha(path)))
        path=root/f'{split}_keys.csv'
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        (OUT/path.name).write_bytes(path.read_bytes())
        print(split,len(rows),sha(path),flush=True)

if __name__=='__main__':prepare(Path(sys.argv[1]))
