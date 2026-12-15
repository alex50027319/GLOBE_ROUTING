"""Executable regression on the real ns-3 driver, including factual branches."""
from pathlib import Path
import csv
import gzip
import json
import subprocess
import sys
import tempfile

root=Path(sys.argv[1])
tr=root/'traces'
out=Path('review/EchoRL')
def run(seed,ch,method,budget='1',weights='-',path='-',margin='0',exe='sim'):
    models=root/weights if weights!='-' else '-'
    cmd=[root/exe,tr/seed,ch,method,tr/'weights',budget,models,path,margin]
    return subprocess.check_output(cmd,timeout=30).decode().strip().split(',')

for tag in ['reference','learned']:
    with gzip.open(out/f'{tag}.csv.gz','rt') as f:
        r=csv.reader(f)
        names=next(r)
        for values in r:
            seed,ch,label=values[:3]
            if int(seed)>530001:break
            specs={a.split('/')[0]:a.split('/')[1:] for a in json.loads((out/'selected.json').read_text())['arms']}
            args=specs.get(label,[dict(two='rule').get(label,label),values[names.index('budget')],'-','0'])
            got=run(seed,ch,*args[:3],margin=args[3]);got[2]=label
            assert got==values,(tag,seed,ch,label)
print('PASS 140 paired benchmark replays')

count=0
for tag in ['confirm','short']:
    with gzip.open(out/f'{tag}.csv.gz','rt') as f:
        r=csv.reader(f)
        next(r)
        for values in r:
            seed,ch,label=values[:3]
            if int(seed)>540001:break
            method=dict(rapid='rule',q1='mc',short='mc').get(label,label)
            got=run(seed,ch,method,weights='q1.dat' if method=='mc' else '-',
                    margin='0.1' if method=='mc' else '0',exe='rapid' if tag=='short' else 'sim')
            got[2]=label
            assert got==values,(tag,seed,ch,label)
            count+=1
assert count==60
print('PASS 60 follow-up replays including both shortened timers')

with tempfile.TemporaryDirectory() as tmp:
    for stage in [1,2]:
        tag=f'round{stage}'
        with gzip.open(out/f'{tag}.csv.gz','rt') as f, gzip.open(out/f'{tag}.bin.gz','rb') as data:
            r=csv.reader(f)
            header=next(r)
            for _ in range(10):
                truth=next(r)
                seed,ch=truth[:2];budget=truth[header.index('budget')]
                log=Path(tmp)/'sample'
                method,weights,margin=('rule','-','0') if stage==1 else ('mc','q1.dat','0.04')
                factual=run(seed,ch,method,budget,weights,log,margin)
                base=run(seed,ch,method,budget,weights,margin=margin)
                assert factual==base and truth[3:]==base[3:]
                got=log.read_bytes()
                for i in range(0,len(got),628):
                    assert len(data.read(12))==12 and got[i:i+628]==data.read(628)
print('PASS paired counterfactual rewards and factual outcomes with and without forking')
