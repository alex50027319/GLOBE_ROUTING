"""Run the two 150-packet literature profiles using a fixed checkpoint."""
from .profiles import ARMS, PROFILES, SWEEP
from implementations.echo_rl.simulate import FIELDS
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,sys,os,csv,subprocess

def main(root,out,sweep=False):
    columns=['profile','trace_sha256']+FIELDS[:-24]+['data_rx']+[f'd{k}' for k in range(150)]+[f'h{k}' for k in range(150)]
    model=Path('review/Flare/models/new.dat')
    assert hashlib.sha256(model.read_bytes()).hexdigest()=='fc599e38251cf2402de7e952becde2ebb12a0f8b3b90bd98fe267734c3ac1cc7'
    def run(job):
        name,i,p=job;folder=root/'profiles'/name
        trace=folder/str(i)
        cmd=[str(folder/'sim'),str(trace),'clean',p,str(root/'traces/weights'),
             '3' if p in ['fr','rule','mc','evor','geor'] else '1',str(model) if p=='mc' else '-','-','.04' if p=='mc' else '0']
        r=subprocess.run(cmd,text=True,capture_output=True,timeout=240)
        row=[name,hashlib.sha256(trace.read_bytes()).hexdigest()]+r.stdout.strip().split(',')
        if r.returncode or len(row)!=len(columns) or row[4]!=p: raise RuntimeError((job,r.stderr[:620],len(row)))
        return row
    with ThreadPoolExecutor(int(os.environ.get('JOBS','8'))) as pool,out.open('w',newline='') as stream:
        w=csv.writer(stream,lineterminator='\n')
        w.writerow(columns)
        for i,row in enumerate(pool.map(run,[(k,i,p)for k in (SWEEP if sweep else PROFILES) for i in range(10) for p in (ARMS[:8] if sweep else ARMS)]),1):
            w.writerow(row);stream.flush()
            if i%10==0:print(i,flush=True)
if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),'--sweep' in sys.argv)
