// SPDX-License-Identifier: GPL-2.0-only
// Single isolated ns-3.46 process per paired arm. Local host byte order on one host.
#include "policy.h"
#include <ns3/core-module.h>
#include <ns3/network-module.h>
#include <ns3/mobility-module.h>
#include <ns3/wifi-module.h>
#include <ns3/energy-module.h>
#include <ns3/internet-module.h>
#include <ns3/aodv-module.h>
#include <ns3/olsr-module.h>
#include <random>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>

using namespace ns3;
using namespace echo;
constexpr int K=12;
constexpr uint16_t Hello=0x88b5, Data=0x88b6, Rescue=0x88b7;
constexpr int Hsize=35, Dsize=512+35;
using Bytes=array<uint8_t,Dsize>;
inline double now(){ return Simulator::Now().GetSeconds(); }
inline int birth(int i){return 2500000+i*60000;}
inline void put(Bytes& b,int i,uint32_t x){std::memcpy(&b[i],&x,4);}
inline uint32_t get(const Bytes& b,int i){uint32_t x; std::memcpy(&x,&b[i],4);return x;}
inline void storeVec(Bytes& b,int i,Vector p){
    float a[3]={float(p.x),float(p.y),float(p.z)};
    std::memcpy(&b[i],a,12);
}
inline Vector readVec(const Bytes& b,int i){
    float a[3]; std::memcpy(a,&b[i],12); return Vector(a[0],a[1],a[2]);
}
inline uint32_t bitmap(const Bytes& b,int i){return get(b,i)&0xffffff;}
inline void mask(Bytes& b,int i,uint32_t x){std::memcpy(&b[i],&x,3);}

struct Job {
    Bytes bytes;
    int prev, last=-1, attempts=0;
    uint32_t tried=0;
    bool returning=false;
};
struct Simulation {
    Policy policy;
    std::string channel;
    NodeContainer nodes;
    NetDeviceContainer dev;
    energy::DeviceEnergyModelContainer energyModels;
    Ptr<MatrixPropagationLossModel> loss;
    Ptr<Socket> source, sink;
    Ipv4Address target;
    int src,dst,seed;
    std::mt19937 rng;
    array<Ptr<WaypointMobilityModel>,N> mob;
    array<Table,N> tables{};
    array<array<bool,K>,N> saw{}, returned{};
    array<array<EventId,K>,N> pending{};
    int broadcasts=0, contenders=0, cancelled=0, winners=0;
    array<int64_t,K> delay{};
    array<int,K> hops{};
    array<int,N> helloSeq{};
    std::map<uint64_t,std::pair<int,Job>> inflight;
    int duplicates=0, sent=0, attempts=0, drops=0, acked=0, changes=0, blind=0;
    int noexit=0, backtracks=0, exhausted=0, delivered=0, ttl=0, hellos=0, helloRx=0;
    int phyPackets=0, airBytes=0, ackFrames=0, dataFrames=0, blocked=0, triedBlind=0;
    double warmJ=0, joules=0, airtime=0;
    Vector goalFix,goalVel;
    bool native() const {return policy.name=="aodv"||policy.name=="olsr";}
    void topology(std::istream& f) {
        f>>src>>dst>>seed;
        if(!f||src==dst||src<0||dst<0||src>=N||dst>=N) throw std::runtime_error("bad input");
        rng.seed(seed);
        RngSeedManager::SetSeed(81239); RngSeedManager::SetRun(seed);
        nodes.Create(N);
        for(int i=0;i<N;i++) {
            mob[i]=CreateObject<WaypointMobilityModel>();
            mob[i]->SetAttribute("LazyNotify",BooleanValue(true));
            nodes.Get(i)->AggregateObject(mob[i]);
        }
        for(int j=0;j<71;j++) for(int i=0;i<N;i++){
            Vector p; f>>p.x>>p.y>>p.z;
            if(!f) throw std::runtime_error("bad trace");
            mob[i]->AddWaypoint(Waypoint(MilliSeconds(50*j),p));
        }
    }
    void updateLoss(){
        // Ordered pair losses affect all frames including ACK, HELLO and ARP.
        for(int u=0;u<N;u++) for(int v=0;v<N;v++) if(u!=v){
            double r=rng()/4294967296.;
            double prob=channel=="clean"?0.:channel=="p10"?.1:.25;
            bool impaired=r<prob;
            blocked+=impaired;
            double db=channel=="soft"?10.:200.;
            loss->SetLoss(mob[u],mob[v],impaired?db:0.,false);
        }
    }
    void tx(Ptr<const Packet> p, double) {
        airBytes+=p->GetSize(); phyPackets++;
        WifiMacHeader h; p->PeekHeader(h);
        ackFrames+=h.IsAck();
        if(h.IsData() && p->GetSize()>=512) dataFrames++;
    }
    void state(Time,Time dur,WifiPhyState st){
        if(st==WifiPhyState::TX) airtime+=dur.GetSeconds();
    }
    void radio(){
        auto path=CreateObject<LogDistancePropagationLossModel>();
        path->SetReference(1.,46.68); path->SetPathLossExponent(2.2);
        loss=CreateObject<MatrixPropagationLossModel>();
        loss->SetDefaultLoss(0.);
        path->SetNext(loss);
        if(channel!="soft") {
            auto limit=CreateObject<RangePropagationLossModel>();
            limit->SetAttribute("MaxRange",DoubleValue(R)); loss->SetNext(limit);
        }
        updateLoss();
        if(channel=="switch") for(int j=1;j<=8;j++)
            Simulator::Schedule(MilliSeconds(j*400),&Simulation::updateLoss,this);
        auto medium=CreateObject<YansWifiChannel>();
        medium->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
        medium->SetPropagationLossModel(path);
        YansWifiPhyHelper phy;
        phy.SetChannel(medium);
        phy.Set("TxPowerStart",DoubleValue(16.)); phy.Set("TxPowerEnd",DoubleValue(16.));
        WifiHelper wifi;
        wifi.SetStandard(WIFI_STANDARD_80211a);
        wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
            "DataMode",StringValue("OfdmRate6Mbps"),"ControlMode",StringValue("OfdmRate6Mbps"),
            "NonUnicastMode",StringValue("OfdmRate6Mbps"));
        WifiMacHelper mac;
        mac.SetType("ns3::AdhocWifiMac","FrameRetryLimit",UintegerValue(native()?3:1));
        dev=wifi.Install(phy,mac,nodes);
        WifiHelper::AssignStreams(dev,100);
        BasicEnergySourceHelper supply;
        supply.Set("BasicEnergySourceInitialEnergyJ",DoubleValue(500));
        supply.Set("BasicEnergySupplyVoltageV",DoubleValue(3.));
        auto sources=supply.Install(nodes);
        WifiRadioEnergyModelHelper radios;
        radios.Set("IdleCurrentA",DoubleValue(.273));
        radios.Set("CcaBusyCurrentA",DoubleValue(.273));
        radios.Set("TxCurrentA",DoubleValue(.380));
        radios.Set("RxCurrentA",DoubleValue(.313));
        energyModels=radios.Install(dev,sources);
        for(int i=0;i<N;i++){
            auto wd=DynamicCast<WifiNetDevice>(dev.Get(i));
            auto m=wd->GetMac();
            bool ok=wd->GetPhy()->TraceConnectWithoutContext("PhyTxBegin",MakeCallback(&Simulation::tx,this));
            ok&=wd->GetPhy()->GetState()->TraceConnectWithoutContext("State",MakeCallback(&Simulation::state,this));
            if(!native()){
                wd->SetReceiveCallback(MakeCallback(&Simulation::receive,this));
                if(policy.rescue()) wd->SetPromiscReceiveCallback(MakeCallback(&Simulation::overhear,this));
                ok&=m->TraceConnectWithoutContext("DroppedMpdu",MakeCallback(&Simulation::drop,this));
                ok&=m->TraceConnectWithoutContext("AckedMpdu",MakeCallback(&Simulation::ack,this));
                std::mt19937 clock(seed*31u+991*i);
                double t=Period*clock()/4294967296.;
                while(t<3.499){
                    Simulator::Schedule(Seconds(t),&Simulation::hello,this,i);
                    t+=Period*(.9+.2*clock()/4294967296.);
                }
            }
            if(!ok) throw std::runtime_error("missing Wi-Fi trace");
        }
    }
    void hello(int u){
        auto& t=tables[u];
        State s{u,dst,0,mob[u]->GetPosition(),mob[u]->GetVelocity(),{},now(),0,0};
        uint32_t echo=0;
        for(int i=0;i<N;i++) if(now()-t[i].time<=1.) echo|=bit(i);
        // [sender:1,position:12,velocity:12,time:4,echo:3,word:1,sequence:2]
        Bytes b{}; b[0]=u;storeVec(b,1,s.pos);storeVec(b,13,s.vel);
        put(b,25,Simulator::Now().GetMicroSeconds()); mask(b,29,echo);
        b[32]=advertise(t,s); b[33]=helloSeq[u]++;
        hellos++;
        dev.Get(u)->Send(Create<Packet>(b.data(),Hsize),Mac48Address::GetBroadcast(),Hello);
    }
    void arrived(int seq,int h){
        if(seq<0||seq>=K) throw std::runtime_error("invalid id");
        if(delay[seq]) {duplicates++;return;}
        delay[seq]=Simulator::Now().GetNanoSeconds()-int64_t(birth(seq))*1000;
        hops[seq]=h; delivered++;
    }
    bool overhear(Ptr<NetDevice> device,Ptr<const Packet> p,uint16_t proto,const Address&,
                  const Address&,NetDevice::PacketType) {
        if(proto!=Data||p->GetSize()!=Dsize) return false;
        Bytes b{};p->CopyData(b.data(),Dsize);
        auto& ev=pending[device->GetNode()->GetId()].at(get(b,7));
        if(ev.IsPending()){ev.Cancel();cancelled++;}
        return true;
    }
    void contend(int u, Bytes b, double upstreamDistance) {
        int seq=get(b,7);
        if(saw[u][seq] || (bitmap(b,0)&bit(u)) || pending[u][seq].IsPending()) return;
        Vector goal=readVec(b,11)+(now()-2.)*readVec(b,23);
        Vector pos=mob[u]->GetPosition();
        double left=len(goal-pos), progress=upstreamDistance-left;
        State state{u,dst,bitmap(b,0)|bit(u),pos,mob[u]->GetVelocity(),goal,now(),0.,0};
        int word=advertise(tables[u],state);
        bool route=word && !(state.seen&bit(word&31));
        if(progress<12 && !route) return;
        if(left>R && candidates(tables[u],state,false).empty()) return;
        // A relay can cancel only if it actually decoded another relay's frame.
        int timer=120+int((1.-std::clamp(progress/R,0.,1.))*850)+(route?0:800)+u*5;
        contenders++;
        pending[u][seq]=Simulator::Schedule(MicroSeconds(timer),[this,u,seq,b]()mutable{
            if(saw[u][seq]) return;
            winners++; saw[u][seq]=true;
            mask(b,0,bitmap(b,0)|bit(u));
            forward(u,Job{b,b[3]});
        });
    }
    bool receive(Ptr<NetDevice> device,Ptr<const Packet> p,uint16_t proto,const Address&){
        int u=device->GetNode()->GetId();
        Bytes b{}; p->CopyData(b.data(),Dsize);
        if(proto==Hello && p->GetSize()==Hsize) {
            auto& e=tables[u].at(b[0]);
            e.p=readVec(b,1);e.vel=readVec(b,13);e.time=get(b,25)*1e-6;
            if(policy.adaptive()) e.rxDistance=len(e.p-mob[u]->GetPosition());
            e.echo=bitmap(b,29);e.word=b[32];helloRx++;
            return true;
        }
        if(proto==Rescue&&p->GetSize()==Dsize+4){
            if(u==dst) arrived(get(b,7),b[5]);
            else {
                float dist;
                p->CreateFragment(Dsize,4)->CopyData(reinterpret_cast<uint8_t*>(&dist),4);
                contend(u,b,dist);
            }
            return true;
        }
        if(proto!=Data||p->GetSize()!=Dsize) return false;
        int seq=get(b,7);
        if(u==dst){arrived(seq,b[5]);return true;}
        // Only one deliberate return can revisit a vertex. MAC ACK loss can cause
        // duplicate branches. Suppress them locally, never consult sink state.
        if((b[6]&3)==2){
            if(returned[u].at(seq)) return true;
            returned[u][seq]=true; b[6]=(b[6]&4)|1;
        } else if(saw[u].at(seq)) return true;
        saw[u][seq]=true;
        mask(b,0,bitmap(b,0)|bit(u));
        Simulator::Schedule(MicroSeconds(100),&Simulation::forward,this,u,Job{b,b[3]});
        return true;
    }
    void forward(int u,Job j){
        auto& b=j.bytes;
        if(b[5]>=16){ttl++;return;}
        int seq=get(b,7);
        double elapsed=(Simulator::Now().GetMicroSeconds()-birth(seq))/1000.;
        State s{u,dst,bitmap(b,0),mob[u]->GetPosition(),mob[u]->GetVelocity(),
                readVec(b,11)+(now()-2.)*readVec(b,23),now(),elapsed,int(b[6]&3)};
        auto& table=tables[u];
        int v=j.returning?j.prev:policy.choose(table,s,j.tried,j.last);
        if(policy.rescue() && !(b[6]&4) && !j.returning){
            bool stuck=(v<0 && (j.prev<0 || (b[6]&3))) || j.attempts==2;
            if(policy.name!="late" && !policy.extended(table,now()) && v>=0 && v!=dst){
                const auto& e=table[v];
                bool route=e.word && !(s.seen&bit(e.word&31));
                double progress=len(s.goal-s.pos)-len(e.p+(now()-e.time)*e.vel-s.goal);
                if(!route && (progress<=0 || !(e.echo&bit(u)))) stuck=true;
            }
            if(stuck){
                // The branch's one recovery flag is on the wire. This consumes
                // one of three attempts and terminates this sender's attempts.
                b[6]|=4; b[5]++; b[3]=u;
                float dist=len(s.goal-s.pos);
                auto frame=Create<Packet>(b.data(),Dsize);
                frame->AddAtEnd(Create<Packet>(reinterpret_cast<uint8_t*>(&dist),4));
                broadcasts++;
                if(!dev.Get(u)->Send(frame,Mac48Address::GetBroadcast(),Rescue))
                    throw std::runtime_error("rescue enqueue");
                return;
            }
        }
        if(v<0) {
            if(j.prev<0||(b[6]&3)||s.now-table[j.prev].time>2.) {noexit++;return;}
            auto& e=table[j.prev];
            if((policy.name=="mutual"&&!(e.echo&bit(u))) ||
                len(e.p+(s.now-e.time)*e.vel-s.pos)>R) {noexit++;return;}
            v=j.prev;
            j.returning=true;backtracks++;
        }
        if(j.last>=0&&v!=j.last) changes++;
        if(v==dst && now()-table[v].time>2.) {
            blind++;
            if(!j.attempts) triedBlind++;
        }
        j.last=v; j.tried|=bit(v); j.attempts++;
        Bytes wire=b; wire[3]=u; wire[5]++; if(j.returning) wire[6]=(b[6]&4)|2;
        auto p=Create<Packet>(wire.data(),Dsize);
        inflight.emplace(p->GetUid(),std::make_pair(u,j));
        attempts++;
        if(!dev.Get(u)->Send(p,dev.Get(v)->GetAddress(),Data)) throw std::runtime_error("enqueue");
    }
    void ack(Ptr<const WifiMpdu> m){
        auto it=inflight.find(m->GetPacket()->GetUid());
        if(it==inflight.end()) return;
        auto& [u,j]=it->second;
        tables[u][j.last].ack=now();acked++;
        inflight.erase(it);
    }
    void drop(WifiMacDropReason,Ptr<const WifiMpdu> m){
        auto it=inflight.find(m->GetPacket()->GetUid());
        if(it==inflight.end()) return;
        auto [u,j]=it->second;
        inflight.erase(it);
        tables[u][j.last].fail=now();drops++;
        if(j.attempts>=3){exhausted++;return;}
        Simulator::Schedule(MicroSeconds(100*j.attempts),&Simulation::forward,this,u,j);
    }
    void udpRx(Ptr<Socket> s){
        while(auto p=s->Recv()){
            Bytes b{}; p->CopyData(b.data(),4); arrived(get(b,0),-1);
        }
    }
    void internet(){
        InternetStackHelper ip; ip.SetIpv6StackInstall(false);
        OlsrHelper olsr; AodvHelper aodv;
        if(policy.name=="aodv") ip.SetRoutingHelper(aodv);
        else {
            olsr.Set("HelloInterval",TimeValue(Seconds(.5)));
            olsr.Set("TcInterval",TimeValue(Seconds(1.)));
            ip.SetRoutingHelper(olsr);
        }
        ip.Install(nodes); ip.AssignStreams(nodes,4000);
        if(policy.name=="aodv") aodv.AssignStreams(nodes,8000);
        else olsr.AssignStreams(nodes,8000);
        Ipv4AddressHelper addr; addr.SetBase("10.5.1.0","255.255.255.0");
        target=addr.Assign(dev).GetAddress(dst);
        sink=Socket::CreateSocket(nodes.Get(dst),UdpSocketFactory::GetTypeId());
        if(sink->Bind(InetSocketAddress(Ipv4Address::GetAny(),3333))) throw std::runtime_error("bind");
        sink->SetRecvCallback(MakeCallback(&Simulation::udpRx,this));
        source=Socket::CreateSocket(nodes.Get(src),UdpSocketFactory::GetTypeId());
    }
    void inject(int i){
        Bytes b{}; sent++;
        if(native()){
            put(b,0,i);
            source->SendTo(Create<Packet>(b.data(),512),0,InetSocketAddress(target,3333));
            return;
        }
        // [visited:3,prev,dst,hops,return flag,id:4,preloaded sink fix:24,payload:512]
        mask(b,0,bit(src)); b[4]=dst; put(b,7,i);
        storeVec(b,11,goalFix);storeVec(b,23,goalVel);
        saw[src][i]=true;
        Simulator::Schedule(MicroSeconds(100),&Simulation::forward,this,src,Job{b,-1});
    }
    double readEnergy(){
        double sum=0.;
        for(unsigned i=0;i<energyModels.GetN();i++) sum+=energyModels.Get(i)->GetTotalEnergyConsumption();
        return sum;
    }
    void run(){
        radio();
        if(native()) internet();
        Simulator::Schedule(Seconds(2.),[this]{
            goalFix=mob[dst]->GetPosition();goalVel=mob[dst]->GetVelocity();
        });
        Simulator::Schedule(Seconds(2.5),[this]{warmJ=readEnergy();});
        for(int i=0;i<K;i++) Simulator::Schedule(MicroSeconds(birth(i)),&Simulation::inject,this,i);
        Simulator::Stop(Seconds(3.5));
        Simulator::Run();
        joules=readEnergy();
        if(!native() && (attempts!=acked+drops || attempts+broadcasts!=dataFrames || !inflight.empty()))
            throw std::runtime_error("MAC attempts mismatch "+std::to_string(attempts)+"/"+
                std::to_string(acked)+"/"+std::to_string(drops)+"/"+std::to_string(dataFrames));
        if(sent!=K||joules<68.79||joules>100.) throw std::runtime_error("simulation incomplete");
        std::cout<<std::setprecision(12)<<seed<<','<<channel<<','<<policy.name<<','<<src<<','<<dst
            <<','<<blocked<<','<<sent<<','<<delivered<<','<<duplicates<<','<<attempts<<','<<acked
            <<','<<drops<<','<<changes<<','<<triedBlind<<','<<blind<<','<<noexit<<','<<backtracks
            <<','<<exhausted<<','<<ttl<<','<<hellos<<','<<helloRx<<','<<phyPackets<<','<<dataFrames
            <<','<<ackFrames<<','<<airBytes<<','<<airtime<<','<<warmJ<<','<<joules
            <<','<<broadcasts<<','<<contenders<<','<<cancelled<<','<<winners;
        for(auto d:delay) std::cout<<','<<d;
        for(auto h:hops) std::cout<<','<<h;
        std::cout<<'\n';
        Simulator::Destroy();
    }
};

int main(int argc,char** argv){
    if(argc!=5) return 2;
    Simulation sim;
    std::ifstream f(argv[1]); sim.topology(f);
    sim.channel=argv[2];sim.policy.name=argv[3];
    std::ifstream models(argv[4],std::ios::binary);
    while(models.peek()!=EOF){
        sim.policy.nets.emplace_back();sim.policy.nets.back().load(models);
    }
    if(sim.policy.nets.empty()) throw std::runtime_error("no weights");
    sim.run();
}
