"""Post-hoc literature-inspired sensitivity arms. No changes to the enrolled policies."""
from pathlib import Path
import sys
from .build import build

def emit(path):
    build(path)
    src=path.read_text()
    def edit(a,b):
        nonlocal src
        assert src.count(a)==1,a
        src=src.replace(a,b)
    edit('    learn::Controller agent;', '''    learn::Controller agent;
    struct Estimate {
        int seq=-1;
        double prr=1,pe=1, trend=0;
        double q=0, advertised=0, ls=0;
        bool trained=false;
    };
    Estimate cache[N][N]{};
    bool evo() const {return agent.arm=="evo" || agent.arm=="evor";}
    int bytes() const {return Hsize+(evo()?4:0);}
    double maxq(int u){
        double q=0;
        for(int i=0;i<N;i++) if(now()-tables[u][i].time<=1. && cache[u][i].trained)
            q=max(q,cache[u][i].q);
        return q;
    }
    // Adapted from the projection, LET and adaptive PRR smoother in
    // Drones 2026, 10, 150, Eqs. 10-18. A PRR sample covers sequence gaps.
    void observe(int u,int v,int seq,float best){
        auto& z=cache[u][v];
        double x=1./max(1,seq-z.seq);
        double gap=std::abs(x-z.prr);
        double a=gap<.20?.6:gap<=.5?.4:.1;
        double y=a*z.pe+(1-a)*x;
        z.trend=y-z.pe;z.pe=y;z.seq=seq;z.prr=x;z.advertised=best;
    }
    void feedback(int u,int v,bool ok){
        if(!evo())return;
        auto& z=cache[u][v];
        bool hole=!(tables[u][v].echo&~bit(u));
        bool terminal=!ok||v==dst||hole;
        double reward=!ok?-10.:v==dst?10.:hole?-10.:z.ls;
        z.q=.5*(z.trained?z.q:z.ls)+.5*(reward+(terminal?0.:.8*z.advertised));
        z.trained=true;
    }
    int rank(const Table& table,const State& s,const Job& j,int fallback){
        if(fallback==s.dst && agent.active)return fallback;
        auto list=candidates(table,s,false,j.tried,R);
        if(list.empty())return fallback;
        auto goal=s.goal-s.pos;
        bool bypass=true;
        for(auto& a:list){
            if(a.id==s.dst)return s.dst;
            if(a.progress>0)bypass=false;
        }
        int pick=-1;double high=-1.e9;
        for(auto& a:list){
            int v=a.id;
            auto& e=table[v];
            auto& z=cache[s.u][v];
            Vector x=e.p+(s.now-e.time)*e.vel-s.pos;
            double d1=(x*goal)/max(.001,len(goal));
            double p=(d1+std::sqrt(max(0.,R*R-x*x+d1*d1)))/(2*R);
            double l=min(let(x,e.vel-s.vel)/2.,1.);
            // No coefficient schedule is provided for fusion. Normalize positive
            // quality, progress and duration weights at each decision.
            double quality=std::clamp(z.pe*min(1.,.60/max(.01,a.age)),0.,1.);
            double w=1.+z.trend,wp=1.+p,wl=1.+l;
            z.ls=(quality*w+wp*p+wl*l)/(w+wp+wl);
            double score=z.trained?z.q:z.ls;
            auto exits=e.echo&~s.seen&~bit(v);
            if(!exits)score-=1.;
            if(bypass) score+=.5*(exits?1.:0.)+.5*std::clamp(z.advertised/10.,-1.,1.);
            if(!evo())score=a.progress;
            if(score>high){high=score;pick=v;}
        }
        return pick;
    }''')
    edit('        hellos++;','''        if(evo()){
            float best=maxq(u);
            std::memcpy(b.data()+Hsize,&best,4);
        }
        hellos++;''')
    edit('b.data(),Hsize)','b.data(),bytes())')
    edit('p->GetSize()==Hsize) {','''p->GetSize()==uint32_t(bytes())) {
            if(evo()){
                float best;
                std::memcpy(&best,b.data()+Hsize,4);
                observe(u,b[0],b[33],best);
            }''')
    edit('        tables[u][j.last].ack=now();','        feedback(u,j.last,true); tables[u][j.last].ack=now();')
    edit('        tables[u][j.last].fail=now();','        feedback(u,j.last,false); tables[u][j.last].fail=now();')
    edit('        if(policy.rescue() && !j.returning){','''        if(!j.returning)v=rank(table,s,j,v);
        if(policy.rescue() && !j.returning){''')
    edit('    sim.run();','''    if(!sim.evo() && sim.agent.arm!="geo" && sim.agent.arm!="geor")return 3;
    bool match=sim.agent.arm=="evor"||sim.agent.arm=="geor";
    sim.agent.active=sim.agent.forceRule=match;
    sim.policy.name=match?"light":"redirect";
    sim.run();''')
    path.write_bytes(('#include <cstring>\n'+src).encode())
if __name__=='__main__':emit(Path(sys.argv[1]))
