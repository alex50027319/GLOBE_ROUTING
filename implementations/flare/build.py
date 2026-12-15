"""Versioned changes on top of the original short-timer driver."""
from pathlib import Path
import sys
from implementations.echo_rl.followup import short

def build(dest,with_switch=False):
    short(dest)
    src=dest.read_text()
    def patch(a,b):
        nonlocal src
        if src.count(a)!=1:raise ValueError(a)
        src=src.replace(a,b)
    h=Path('implementations/echo_rl/control.h').read_text()
    assert h.count('lim>2')==1
    h=h.replace('lim>2','lim>3')
    patch('#include "control.h"',h)
    # Keep the same medium, packet format, energy model and 3-attempt limit.
    patch('    learn::Controller agent;', '''    learn::Controller agent;
    bool extended() const {return agent.active && agent.arm!="early";}
    ''')
    patch('if(progress<12 && !route) return;', '''bool front=left<=R;
        // A relay may be in a one-way corridor with NO incoming beacon from ahead.
        // Admit a short detour only when a second broadcast is still available.
        bool spare=int(b[6]>>2)<agent.budget;
        if(extended()){
            if(!front && !route && progress<(spare?-28.:0.)) return;
        } else if(progress<12 && !route) return;''')
    patch('if(left>R && candidates(tables[u],state,false).empty()) return;',
          'if(left>R && !(extended() && spare) && candidates(tables[u],state,false).empty()) return;')
    patch('        timer=120+(timer-120)/4;', '''        timer=120+(timer-120)/4;
        if(extended()){
            double advance=std::clamp(progress/R,0.,1.);
            // Prioritize the last hop and a verified onward route. Spread the
            // other candidates to limit simultaneous transmissions.
            timer=90+int(210*(1.-advance))+u*3+(front?0:route?130:progress>=0?365:850);
        }''')
    patch('            stuck=stuck && available;', '''            if(extended() && available && v!=dst && !policy.extended(table,now())){
                // Missing forward evidence is different from a temporarily lost ACK.
                // One-to-many transmission discovers receivers hidden on the reverse link.
                bool path=v>=0 && table[v].word && !(s.seen&bit(table[v].word&31));
                bool verified=v>=0 && ((table[v].echo&bit(u)) ||
                        (table[v].ack>table[v].fail && now()-table[v].ack<.35));
                if(v<0 || (!path && (!verified || j.attempts || (b[6]>>2)))) stuck=true;
            }
            stuck=stuck && available;''')
    if with_switch:
        patch('struct Simulation {','#include "switch.h"\nstruct Simulation {\n    sg::Model sgModel;')
        patch('        if(policy.rescue() && !j.returning){','''        if(sgModel.active && !j.returning){
            if(!sgModel.oracle) v=sgModel.choose(table,s,j,v,0xffffff);
            else {
                // Diagnostic only. Current directed graph and kinematics from simulator.
                // This branch is absent from the learning and FLARE executables.
                Table full{};
                for(int a=0;a<N;a++){
                    full[a].time=now();
                    full[a].p=mob[a]->GetPosition();
                    full[a].vel=mob[a]->GetVelocity();
                }
                auto fillOutgoing=[&](int a){
                    for(int k=0;k<N;k++)if(a!=k && loss->CalcRxPower(0.,mob[a],mob[k])>-100.)
                        full[a].echo|=bit(k);
                };
                fillOutgoing(u);
                for(int a=0;a<N;a++)if(full[u].echo&bit(a))fillOutgoing(a);
                State exact=s;
                exact.goal=full[dst].p;
                v=sgModel.choose(full,exact,j,v,full[u].echo);
            }
        }
        if(policy.rescue() && !j.returning){''')
        patch('    sim.run();','''    if(sim.agent.arm=="sg" || sim.agent.arm=="sgplus" || sim.agent.arm=="sgnow"){
        sim.sgModel.load(argv[6]);
        sim.sgModel.plus=sim.agent.arm=="sgplus";
        sim.sgModel.oracle=sim.agent.arm=="sgnow";
        if(sim.sgModel.oracle && sim.channel!="p10" && sim.channel!="p25")return 2;
        sim.policy.name=sim.sgModel.plus?"light":"redirect";
        sim.agent.active=sim.agent.forceRule=sim.sgModel.plus;
    }
    sim.run();''')
    dest.write_bytes(src.encode())

if __name__=='__main__':build(Path(sys.argv[1]),'--with-switch' in sys.argv)
