"""Additional paper-parameter sensitivity runs, entirely separate from the original plan."""
from pathlib import Path
import math,random,sys
from .literature import emit
PROFILES={'xu':(40,800,20,350,120,3,25,.1),'xue':(25,500,13.9,870,125,1,512,5.1)}
SWEEP={}
for tag,col,levels in [('range',3,[250,300,400,450]),('side',1,[400,600,1000,1200]),
                       ('nodes',0,[20,30,50,60]),('speed',2,[5,10,40,60])]:
    for level in levels:
        values=list(PROFILES['xu'])
        values[col]=level
        SWEEP[tag+str(level)]=tuple(values)
ARMS=['mc','fast','fr','rule','evo','evor','geo','geor','aodv','olsr']
def generate(folder,name,num=10):
    n,side,v,r,dur,per,sz,first={**PROFILES,**SWEEP}[name]
    folder.mkdir(parents=True,exist_ok=True)
    for i in range(num):
        seed=740000+i+(1000 if name=='xue' else 0)
        rng=random.Random(seed)
        def point():return tuple(rng.uniform(0,side) for _ in range(3))
        # Independent zero-pause 3-D random waypoint, ordered by initial distance to origin.
        initial=sorted((point() for _ in range(n)),key=lambda x:sum(t*t for t in x))
        src=rng.randrange(n//4); dst=n-1-rng.randrange(n//4)
        with (folder/str(i)).open('w',newline='\r\n') as f:
            print(src,dst,seed,file=f)
            for pos in initial:
                way=[(0.,*pos)]
                while way[-1][0]<dur:
                    end=point()
                    speed=v if name=='xue' else rng.uniform(1.,v)
                    dt=math.dist(pos,end)/speed
                    way.append((way[-1][0]+dt,*end));pos=end
                print(len(way),file=f)
                for row in way: print(*row,file=f)
def driver(folder,name):
    n,side,v,r,dur,per,sz,first={**PROFILES,**SWEEP}[name]
    dest=folder/'profile.cc'
    emit(dest)
    src=dest.read_text()
    h=Path('implementations/echo_ns3/policy.h').read_text()
    h=h.replace("N=24","N="+str(n)).replace("R=150., Period=.5",f"R={r}., Period={per}.")
    h=h.replace('uint32_t','uint64_t').replace('1u<<v','1ULL<<v').replace('<<5','<<6')
    h=h.replace('age>1 ||','age>2*Period ||').replace('age>2 ||','age>4*Period ||')
    h=h.replace('e.rxDistance>155.', 'e.rxDistance>R+5.')
    h=h.replace('longLink)?225.:R','longLink)?1.5*R:R')
    src=src.replace('#include "policy.h"',h)
    def change(a,b):
        nonlocal src
        if a not in src:raise ValueError(a)
        src=src.replace(a,b)
    def region(a,b,s):
        nonlocal src
        i=src.index(a);j=src.index(b,i);src=src[:i]+s+src[j:]
    change('K=12;',f'K=150; constexpr int Payload={sz}; constexpr double Start={first}, Stop={dur}.;')
    change('Hsize=35, Dsize=512+35;',f'Hsize=41, Dsize=Payload+40+{28 if name=="xue" else 0};')
    change('2500000+i*60000','int(Start*1e6)+i*800000')
    change('uint32_t tried','uint64_t tried')
    change('uint32_t echo','uint64_t echo')
    change('inline uint32_t bitmap(const Bytes& b,int i){return get(b,i)&0xffffff;}',
     'inline uint64_t bitmap(const Bytes& b,int i){uint64_t x=0;std::memcpy(&x,&b[i],8);return x;}')
    change('mask(Bytes& b,int i,uint32_t x){std::memcpy(&b[i],&x,3);','mask(Bytes& b,int i,uint64_t x){std::memcpy(&b[i],&x,8);')
    change('bitmap(b,0)','bitmap(b,32)')
    change('mask(b,0,','mask(b,32,')
    # Goal vectors occupy bytes 8 to 31. Use bytes 0..3 for sequence, 4..7 for prev/dst/hops/flags.
    change('readVec(b,11)','readVec(b,8)');change('readVec(b,23)','readVec(b,20)')
    change('storeVec(b,11,goalFix);storeVec(b,23,goalVel);','storeVec(b,8,mob[dst]->GetPosition());storeVec(b,20,mob[dst]->GetVelocity());')
    change('get(b,7)','get(b,0)');change('put(b,7,i)','put(b,0,i)')
    for tag in ['b','wire','j.bytes']:
        src=src.replace(tag+'[3]',tag+'[7]')
    change('(now()-2.)*readVec', '(now()-birth(get(b,0))*1.e-6)*readVec')
    change('word&31','word&63');change('word>>5','word>>6')
    change('b[32]=advertise(t,s); b[33]=helloSeq[u]++;','uint16_t w=advertise(t,s);std::memcpy(&b[37],&w,2);b[39]=helloSeq[u]++;')
    change('e.word=b[32];','uint16_t w;std::memcpy(&w,&b[37],2);e.word=w;')
    change('observe(u,b[0],b[33]','observe(u,b[0],b[39]')
    change('wide?225.:R','wide?1.5*R:R')
    change('now()-t[i].time<=1.', 'now()-t[i].time<=2*Period')
    change('now()-tables[u][i].time<=1.','now()-tables[u][i].time<=2*Period')
    change('.60/max(.01,a.age)','1.2*Period/max(.01,a.age)')
    change('.time>2.', '.time>4*Period')
    change('t<3.499','t<Stop-.01')
    change('t+=Period*(.9+.2*clock()/4294967296.);','t+=Period;')
    change('Seconds(2.5)','Seconds(Start-.0001)')
    change('Seconds(3.5)','Seconds(Stop)')
    change('joules<68.79||joules>100.', 'joules<=0||!std::isfinite(joules)')
    change('p->GetSize()>=512','p->GetSize()>=Dsize+30')
    change('b.data(),512','b.data(),Payload')
    change('if(!j.returning)v=rank','if(!j.returning && (evo()||agent.arm=="geo"||agent.arm=="geor"))v=rank')
    change('    int noexit=0,','    int dataRx=0;\n    int noexit=0,')
    change('if(proto==Rescue&&p->GetSize()==Dsize+4){','if(proto==Rescue&&p->GetSize()==Dsize+4){ dataRx++;')
    change('if(proto!=Data||p->GetSize()!=Dsize) return false;\n        int seq=', 'if(proto!=Data||p->GetSize()!=Dsize) return false;\n        dataRx++;int seq=')
    change('        for(auto d:delay)',"        std::cout<<','<<dataRx;\n        for(auto d:delay)")
    region('        for(int j=0;j<71;', '    void updateLoss()', '''        for(int i=0;i<N;i++){
            int count;f>>count;
            for(int j=0;j<count;j++){
                double tm; Vector p; f>>tm>>p.x>>p.y>>p.z;
                if(!f)throw std::runtime_error("bad input");
                mob[i]->AddWaypoint(Waypoint(Seconds(tm),p));
            }
        }
    }
''')
    region('    if(!sim.evo()', '    sim.run();','''    if(sim.agent.arm=="fr" || sim.agent.arm=="geor" || sim.agent.arm=="evor"){
        sim.agent.active=sim.agent.forceRule=true;
        sim.policy.name=sim.agent.arm=="fr"?"fast":"light";
    }
    if(sim.agent.arm=="geo" || sim.agent.arm=="evo") sim.policy.name="redirect";
''')
    if name!='xue':
        # Shadowing and additional Rayleigh loss held constant per ordered pair for 100 ms.
        change('struct Simulation {','''struct PairLoss : public PropagationLossModel {
    unsigned run;
    double DoCalcRxPower(double tx,Ptr<MobilityModel> a,Ptr<MobilityModel> b) const override{
        int u=a->GetObject<Node>()->GetId(),v=b->GetObject<Node>()->GetId();
        uint64_t x=uint64_t(run)*0x9e3779b97f4a7c15ULL+(u*N+v)*100000ULL+Simulator::Now().GetMilliSeconds()/100;
        auto uni=[&](){
            uint64_t z=(x+=0x9e3779b97f4a7c15ULL);
            z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
            z=(z^(z>>27))*0x94d049bb133111ebULL;
            return ((z^(z>>31))>>12)*0x1.0p-52+0x1.0p-53;
        };
        double a1=uni(),a2=uni(),a3=uni();
        return tx-2*std::sqrt(-2*std::log(a1))*std::cos(6.283185307179586*a2)-std::sqrt(-2*std::log(a3));
    }
    int64_t DoAssignStreams(int64_t) override {return 0;}
};
struct Simulation {''')
        path='''        auto path=CreateObject<LogDistancePropagationLossModel>();
        path->SetReference(1.,40.05);path->SetPathLossExponent(2.);
        auto pairLoss=CreateObject<PairLoss>();pairLoss->run=seed;
        auto limit=CreateObject<RangePropagationLossModel>();limit->SetAttribute("MaxRange",DoubleValue(R));
        path->SetNext(pairLoss);pairLoss->SetNext(limit);
'''
        mac='''        phy.Set("RxSensitivity",DoubleValue(-98.));
        WifiHelper wifi;
        wifi.SetStandard(WIFI_STANDARD_80211b);
        wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager","DataMode",StringValue("DsssRate1Mbps"),
            "ControlMode",StringValue("DsssRate1Mbps"),"NonUnicastMode",StringValue("DsssRate1Mbps"));
'''
    else:
        path='''        auto path=CreateObject<FriisPropagationLossModel>();path->SetFrequency(2.412e9);
'''
        mac='''        phy.Set("TxPowerStart",DoubleValue(20.));phy.Set("TxPowerEnd",DoubleValue(20.));
        phy.Set("TxGain",DoubleValue(1.));phy.Set("RxGain",DoubleValue(1.));
        phy.Set("RxSensitivity",DoubleValue(-85.));
        WifiHelper wifi;
        wifi.SetStandard(WIFI_STANDARD_80211g);
        wifi.SetRemoteStationManager("ns3::IdealWifiManager");
'''
    region('        auto path=CreateObject<LogDistancePropagationLossModel>();','        auto medium=',path)
    region('        WifiHelper wifi;','        WifiMacHelper mac;',mac)
    dest.write_bytes(src.encode())
if __name__=='__main__':
    root=Path(sys.argv[1])
    for name in (SWEEP if '--sweep' in sys.argv else PROFILES):
        folder=root/name
        generate(folder,name)
        driver(folder,name)
