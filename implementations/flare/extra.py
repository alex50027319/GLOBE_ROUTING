"""Post-hoc controls. Keep the prior Fast ranking (no ACK-history correction).
Fast-3 changes only the quota. Fast-R also uses the receiver election and fallback.
"""
from .build import build
from pathlib import Path
import sys

def extend(dest):
    build(dest)
    s=dest.read_text()
    def patch(a,b):
        nonlocal s
        assert s.count(a)==1
        s=s.replace(a,b)
    patch('        timer=120+(timer-120)/4;', '        if(agent.arm!="cap")timer=120+(timer-120)/4;')
    patch('    sim.run();','''    if(sim.agent.arm=="fr" || sim.agent.arm=="cap"){
        sim.policy.name="fast";
        sim.agent.active=sim.agent.forceRule=sim.agent.arm=="fr";
    }
    sim.run();''')
    dest.write_bytes(s.encode())

if __name__=='__main__': extend(Path(sys.argv[1]))
