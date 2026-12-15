"""Exercise real 802.11 ACK loss and the ordered-pair channel. Python stdlib only."""
from pathlib import Path
import subprocess
import sys
import tempfile

exe,weights=map(lambda s:str(Path(s).resolve()),sys.argv[1:3])
with tempfile.TemporaryDirectory() as root:
    path=Path(root)/'fixture'
    def run(seed,channel,method,distance=50):
        path.write_text(f'0 1 {seed}\n'+(f'0 0 0\n{distance} 0 0\n'+'450 450 40\n'*22)*71)
        return subprocess.check_output([exe,str(path),channel,method,weights],timeout=10).decode().strip().split(',')
    a=run(137,'clean','rescue')
    assert a==run(137,'clean','rescue')
    assert list(map(int,a[6:12]))==[12,12,0,12,12,0],a
    assert run(137,'clean','rescue',250)[7]=='0'
    seen=set()
    for seed in range(137,201):
        a=run(seed,'p25','rescue')
        received,acked,lost,blind=map(int,(a[7],a[10],a[11],a[13]))
        if received==12 and not acked and lost and blind==12:
            assert run(seed,'p25','redirect')[7]=='0'
            assert int(a[8])>0
            seen.add('data_only')
        if not received and not acked and lost and not blind:
            seen.add('hello_only')
        if len(seen)==2:break
    assert len(seen)==2
    print('PASS unicast, deterministic replay, range cutoff, missing ACK, forward-only and reverse-only')
