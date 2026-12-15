"""Export fixed model tensors and mobility tapes. Run from the repository root."""
from pathlib import Path
import hashlib
import json
import csv
import argparse
import itertools
import numpy as np
from implementations.onward.mobility import make_trace

OUT=Path("review/EchoNS3")
SEEDS=(42,77,123,314,2718)
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(part,n,root):
    root.mkdir(exist_ok=True,parents=True)
    folder=Path('review/EchoEnergy')
    known=json.loads((folder/'selection.json').read_text())['files']
    chunks=[]
    for seed in SEEDS:
        p=folder/'models'/f'cdf_1_{seed}.npz'
        assert sha(p)==known[p.as_posix()]
        with np.load(p) as m:
            buf=b''.join(m[f'p{i}'].astype('<f4').tobytes() for i in range(8))
            assert len(buf)==4*(10086+182)
            chunks.append(buf)
    (root/'weights').write_bytes(b''.join(chunks))
    rows=[]
    for j,(rep,pop,fam,speed) in enumerate(itertools.product(range(n),['ordinary','bottleneck'],'AB',[10,30])):
        key=hashlib.sha256(f'ns346-echo|{part}|{j}'.encode()).hexdigest()[:32]
        p,_,src,dst=make_trace(key,pop,fam,speed)
        seed={'dev':1000,'test':100000,'check':300000}[part]+j
        path=root/str(seed)
        with path.open('w',newline='\n') as f:
            f.write(f'{src} {dst} {seed}\n')
            np.savetxt(f,p.reshape(-1,3),fmt='%.12g')
        rows.append(dict(seed=seed,key=key,pop=pop,family=fam,speed=speed,rep=rep,
                         src=src,dst=dst,trace_sha256=sha(path)))
    with (root/'keys.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print(part,len(rows),'keys',sha(root/'weights'),sha(root/'keys.csv'))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('part',choices=['dev','test','check'])
    ap.add_argument('n',type=int)
    ap.add_argument('folder',type=Path)
    a=ap.parse_args()
    prepare(a.part,a.n,a.folder)
