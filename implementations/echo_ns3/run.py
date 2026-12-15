"""Isolate one simulation per process to reset ns-3 counters and automatic streams."""
import argparse
import csv
import itertools
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COLUMNS=('seed channel policy src dst masks sent delivered duplicates attempts acked drops changes '
         'blind_first blind_total noexit backtracks exhausted ttl hello hello_rx frames data_frames '
         'ack_frames air_bytes tx_s warm_j total_j').split()
COLUMNS += ['broadcasts','contenders','cancelled','winners']+[f'd{i}' for i in range(12)]+[f'h{i}' for i in range(12)]
CHANNELS=['clean','p10','p25','switch','soft']
POLICIES=['expanded','mutual','redirect','guard','noProbe','noMemory','simple','rescue','late','aodv','olsr']

def main():
    p=argparse.ArgumentParser()
    p.add_argument('binary',type=Path)
    p.add_argument('directory',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--channels',nargs='+',default=CHANNELS,choices=CHANNELS)
    p.add_argument('--policies',nargs='+',default=POLICIES,choices=POLICIES+['wide','rule','greedy','probe','adaptive','light','fast'])
    p.add_argument('--jobs',type=int,default=7)
    a=p.parse_args()
    root=a.directory
    with (root/'keys.csv').open() as f:
        ids=[r['seed'] for r in csv.DictReader(f)]
    def run(key):
        seed,channel,policy=key
        cmd=[str(a.binary.resolve()),str(root/seed),channel,policy,str(root/'weights')]
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
        row=result.stdout.strip().split(',')
        if result.returncode or len(row)!=len(COLUMNS) or tuple(row[:3])!=key:
            raise RuntimeError((key,result.returncode,result.stdout,result.stderr))
        return row
    keys=list(itertools.product(ids,a.channels,a.policies))
    assert len(keys)==len(set(keys))
    start=time.monotonic()
    with a.output.open('w',newline='') as f, ThreadPoolExecutor(a.jobs) as pool:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(COLUMNS)
        for i,row in enumerate(pool.map(run,keys),1):
            w.writerow(row)
            if i%500==0 or i==len(keys):
                f.flush()
                print(i,len(keys),round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':
    main()
