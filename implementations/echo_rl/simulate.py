"""Run isolated ns-3 jobs. C++ forks are restricted to the training partition."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
from itertools import product
import os
import struct
import subprocess
import tempfile
import time
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from implementations.echo_ns3.run import CHANNELS,COLUMNS
EXTRAS=['budget','decisions','changed','swapped','casts']
FIELDS=COLUMNS[:-24]+EXTRAS+COLUMNS[-24:]
LOG_BYTES=(144+13)*4

def main():
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path)
    p.add_argument('split',choices=['train','dev','test','confirm'])
    p.add_argument('tag')
    p.add_argument('arms',nargs='+',help='label/algorithm/budget/weights/cutoff or native name')
    p.add_argument('--exe',choices=['sim','rapid'],default='sim')
    p.add_argument('--jobs',type=int,default=7)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int)
    p.add_argument('--channels',nargs='+',choices=CHANNELS,default=CHANNELS)
    a=p.parse_args()
    root=a.directory.resolve()
    traces=root/'traces'
    train=a.split=='train'
    if train and len(a.arms)!=1:raise ValueError('single roll-in only')
    with (traces/(a.split+'_keys.csv')).open() as f:
        seeds=[int(r['seed']) for r in csv.DictReader(f)][a.start:a.end]
    def run(job):
        seed,ch,arm=job
        if '/' in arm: label,algo,lim,net,bias=arm.split('/')
        else:label=algo=arm;lim='1';net='-';bias='0'
        if lim=='mix':lim=str(1+((seed//8+seed%8+CHANNELS.index(ch))%2))
        tmp=folder/f'{seed}-{ch}'
        cmd=[str(root/a.exe),str(traces/str(seed)),ch,algo,str(traces/'weights'),lim,
             str(root/net) if net!='-' else '-',str(tmp) if train else '-',bias]
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=45)
        row=result.stdout.strip().split(',')
        if result.returncode or len(row)!=len(FIELDS) or row[:3]!=[str(seed),ch,algo]:
            raise RuntimeError((job,result.returncode,result.stdout,result.stderr))
        row[2]=label
        buf=bytearray()
        if train:
            data=tmp.read_bytes()
            tmp.unlink()
            assert len(data)%LOG_BYTES==0
            for off in range(0,len(data),LOG_BYTES):
                buf+=struct.pack('<3f',seed,CHANNELS.index(ch),int(lim))
                buf+=data[off:off+LOG_BYTES]
        return row,buf
    jobs=list(product(seeds,a.channels,a.arms))
    assert len(jobs) and len(jobs)==len(set(jobs))
    print('ns-3',a.tag,len(jobs),flush=True)
    t=time.monotonic()
    with tempfile.TemporaryDirectory(dir=root) as foldername:
        folder=Path(foldername)
        with (root/(a.tag+'.csv')).open('w',newline='') as out, \
             open(root/(a.tag+'.bin') if train else os.devnull,'wb') as logs, \
             ThreadPoolExecutor(a.jobs) as pool:
            w=csv.writer(out,lineterminator='\n')
            w.writerow(FIELDS)
            count=0
            for i,(row,data) in enumerate(pool.map(run,jobs),1):
                w.writerow(row);logs.write(data)
                count+=len(data)//640
                if i%250==0 or i==len(jobs):
                    out.flush()
                    print(i,len(jobs),count,round(time.monotonic()-t,1),flush=True)

if __name__=='__main__':main()
