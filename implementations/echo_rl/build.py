"""Compile-time integration with the hash-pinned, unmodified EchoNS3 experiment."""
import sys,hashlib
from pathlib import Path

def build(dest):
    base=Path('implementations/echo_ns3')
    src=(base/'experiment.cc').read_bytes()
    import json
    hashes=json.loads(Path('review/EchoNS3/manifest.json').read_text())['sha256']
    for name in ('experiment.cc','policy.h'):
        p=base/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==hashes[p.as_posix()]
    code=src.decode()
    def insert(a,b):
        nonlocal code
        if code.count(a)!=1:raise ValueError(a)
        code=code.replace(a,b)
    insert('struct Simulation {','#include "control.h"\nstruct Simulation {\n    learn::Controller agent;')
    insert('if(delay[seq]) {duplicates++;','if(delay[seq]) {agent.dup[seq]++;duplicates++;')
    insert('b[6]=(b[6]&4)|1;', 'b[6]=(b[6]&~3)|1;')
    insert('wire[6]=(b[6]&4)|2;', 'wire[6]=(b[6]&~3)|2;')
    insert('if(policy.rescue() && !(b[6]&4) && !j.returning){',
           'if(policy.rescue() && !j.returning){\n            bool available=(b[6]>>2)<agent.budget;')
    insert('            if(stuck){','''            stuck=stuck && available;
            agent.decide(table,s,j,seq,v,stuck,policy.extended(table,now()));
            if(stuck && !available) throw std::runtime_error("budget violated");
            if(stuck){''')
    insert('b[6]|=4;', 'agent.tx[seq]++; b[6]+=4;')
    insert('        attempts++;','        attempts++;agent.tx[seq]++;')
    insert('        Simulator::Stop(Seconds(3.5));','''        if(agent.train) for(int i=0;i<K;i++)
            Simulator::Schedule(MicroSeconds(birth(i)+45000),[this,i]{agent.settle(i,delay[i]);});
        Simulator::Stop(Seconds(3.5));''')
    insert("<<channel<<','<<policy.name","<<channel<<','<<agent.arm")
    insert("        for(auto d:delay)",'''        agent.dump();
        std::cout<<','<<agent.budget<<','<<agent.decisions<<','<<agent.changed<<','<<agent.swapped<<','<<agent.cast;
        for(auto d:delay)''')
    insert('if(argc!=5)', 'if(argc!=9)')
    insert('sim.channel=argv[2];sim.policy.name=argv[3];','''sim.channel=argv[2];
    sim.agent.init(argv[3],sim.seed,std::stoi(argv[5]),argv[6],argv[7],std::stof(argv[8]));
    sim.policy.name=sim.agent.active?"light":argv[3];''')
    dest.write_bytes(code.encode())

if __name__=='__main__':build(Path(sys.argv[1]))
