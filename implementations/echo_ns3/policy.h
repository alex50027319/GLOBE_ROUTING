// Echo-CDF inference and local forwarding logic. No channel or other nodes' tables here.
#pragma once
#include <ns3/vector.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace echo {
using ns3::Vector;
using std::array;
using std::min;
using std::max;
constexpr int N=24, Dim=91;
constexpr double R=150., Period=.5;
constexpr uint32_t bit(int v) { return 1u<<v; }
inline double len(Vector x) { return std::sqrt(x*x); }
inline double let(Vector x, Vector dv) {
    double c=x*x-R*R, a=dv*dv, b=x*dv;
    if(c>0) return 0;
    if(a<=1.e-12) return 60;
    return std::clamp((std::sqrt(max(0.,b*b-a*c))-b)/a,0.,60.);
}

using Features=array<float,Dim>;
struct Network {
    Features mean, scale;
    array<float,91*64> w;
    array<float,64> b;
    array<float,64*48> v;
    array<float,48> c;
    array<float,48*22> h;
    array<float,22> d;
    void load(std::istream& stream) {
        auto read=[&](auto& a) {
            if (!stream.read(reinterpret_cast<char*>(a.data()), sizeof(float)*a.size()))
                throw std::runtime_error("incomplete checkpoint");
        };
        read(mean);read(scale);read(w);read(b);read(v);read(c);read(h);read(d);
    }
    static auto dense(const auto& x, const auto& weights, auto y, bool relu=true) {
        for(size_t i=0;i<x.size();i++)
            for(size_t j=0;j<y.size();j++) y[j]+=x[i]*weights[i*y.size()+j];
        if(relu) for(auto& a:y) a=max(0.f,a);
        return y;
    }
    double value(Features x, double remainingMs) const {
        for(int i=0;i<Dim;i++) x[i]=std::clamp((x[i]-mean[i])*scale[i],-6.f,6.f);
        auto z=dense(dense(dense(x,w,b),v,c),h,d,false);
        double peak=*std::max_element(z.begin(),z.end()), total=0., q=0.;
        int slots=std::clamp(int(remainingMs/5),0,20);
        for(int j=0;j<22;j++) {
            double wj=std::exp(z[j]-peak);
            total+=wj;
            q+=wj*((j<slots)+.25*(j<21)-.002*min(j+1,20));
        }
        return q/total;
    }
};

struct Entry {
    double time=-100., fail=-100., ack=-100.;
    Vector p, vel;
    uint32_t echo=0;
    int word=0;
    double rxDistance=0; // local position at reception vs position in the HELLO
};
using Table=array<Entry,N>;
struct State {
    int u, dst;
    uint32_t seen;
    Vector pos, vel, goal;
    double now, elapsed;
    int back;
};
struct Action {
    int id;
    bool mutual;
    double prior, progress, range2, age;
    int hops;
    Features x{};
};
inline int advertise(const Table& t,const State& s) {
    std::tuple<int,double,double,int> best={8,0.,0.,0};
    for(int v=0;v<N;v++) {
        auto& e=t[v];
        double age=s.now-e.time;
        if(age>1 || !(e.echo&bit(s.u))) continue;
        double life=let(e.p+age*e.vel-s.pos,e.vel-s.vel);
        if(life<.05) continue;
        int hops=1;
        if(v!=s.dst) {
            if(!e.word || (e.word&31)==s.u) continue;
            hops+=(e.word>>5);
        }
        if(hops<=7) best=min(best,std::make_tuple(hops,-min(1.,life),age,v));
    }
    return std::get<0>(best)>7?0:((std::get<0>(best)<<5)|std::get<3>(best));
}

inline std::vector<Action> candidates(const Table& t, const State& s, bool mutualOnly, uint32_t exclude=0, double range=R) {
    std::vector<Action> out;
    uint32_t nodes=0;
    array<int,N> counts{};
    for(int v=0;v<N;v++) {
        auto& e=t[v];
        double age=s.now-e.time;
        bool mutual=e.echo&bit(s.u);
        if(((s.seen|exclude)&bit(v)) || age>2 || (mutualOnly&&!mutual)) continue;
        if(len(e.p+age*e.vel-s.pos)>range) continue;
        nodes|=bit(v);
        for(int i=0;i<N;i++) if((e.echo&~s.seen)&bit(i)) counts[i]++;
    }
    Vector g=s.goal-s.pos;
    double dist=len(g);
    for(int v=0;v<N;v++) if(nodes&bit(v)) {
        auto& e=t[v];
        double age=s.now-e.time;
        Vector x=e.p+age*e.vel-s.pos, dv=e.vel-s.vel;
        double r=len(x), left=len(g-x), margin=max(0.,1-r/R), lifetime=let(x,dv);
        double life=min(lifetime/.25,1.), progress=dist-left;
        double z=10.325508117675781*progress/480.+.09607432782649994*margin+
                 .17794808745384216*life-8.890244483947754*(max(0.,.04-margin)+max(0.,.20-life));
        auto ahead=e.echo&~s.seen, novel=ahead&~nodes;
        int unique=0;
        for(int i=0;i<N;i++) if((novel&bit(i)) && counts[i]==1) unique++;
        bool heard=e.echo&bit(s.dst), direct=heard&&left<=R+3, mutual=e.echo&bit(s.u);
        bool blocked=e.word && (s.seen&bit(e.word&31)), valid=e.word&&!blocked;
        int hop=valid?e.word>>5:8;
        double prior=z+5*direct+bool(novel)-1.2*(!ahead)+(valid?3.5-.48*hop:0.);
        double lateral=len(x-((x*g)/max(g*g,.01))*g)/R;
        double future=len(x+.008*dv)/R;
        Action a{v,mutual,prior,progress,r*r/(R*R),age,hop};
        double f[]={progress/R,margin,life,age,min(lifetime/2,1.),(x*dv)/(max(r,1.)*60),
            len(dv)/60,dist/480.,left/480.,std::popcount(s.seen)/16.,min(s.elapsed/100,2.),
            z/3,lateral,len(x+.025*dv)/R,double(direct),double(heard),
            min(std::popcount(e.echo),12)/12.,min(std::popcount(ahead),8)/8.,
            std::popcount(ahead&nodes)/10.,std::popcount(novel)/10.,min(unique,5)/5.,
            double(bool(novel)),double(!ahead),double(left<=R),double(hop==1),double(hop==2),
            double(valid),double(blocked),(8.-hop)/7.,prior/6.,std::popcount(nodes)/12.,double(s.back)};
        static_assert(std::size(f)==32);
        std::copy_n(f,32,a.x.begin());
        double extra[]={double(mutual),double(age>1.),a.range2,future,double(r/R>.95),
                        std::clamp((future-.9)*10.,0.,1.),double(heard&&mutual)};
        std::copy_n(extra,7,a.x.begin()+84);
        out.push_back(a);
    }
    constexpr int col[]={0,1,3,9,14,15,17,19,20,21,26,28,29};
    for(int j=0;j<13&&!out.empty();j++) {
        float hi=-1e20, lo=1e20, sum=0;
        for(auto& a:out) {
            float q=a.x[col[j]];
            sum+=q; hi=max(hi,q); lo=min(lo,q);
        }
        for(auto& a:out) {
            a.x[32+j]=a.x[col[j]]-hi; a.x[45+j]=sum/out.size();
            a.x[58+j]=hi; a.x[71+j]=lo;
        }
    }
    return out;
}

// One MPDU at a time, at most three attempts at a relay. No access to ACKs of other nodes.
struct Policy {
    std::string name;
    std::vector<Network> nets;
    bool adaptive() const {return name=="adaptive"||name=="light"||name=="fast";}
    bool rescue() const {return name=="rescue"||name=="simple"||name=="late"||name=="noMemory"||name=="noProbe"||adaptive();}
    bool extended(const Table& t, double now) const {
        if(!adaptive()) return false;
        return std::any_of(t.begin(),t.end(),[now](const Entry& e){
            return e.rxDistance>155. && now-e.time<=1.;
        });
    }
    bool guarded() const {return name=="guard"||name=="rule"||rescue();}
    bool probe() const {return (guarded() && name!="noProbe") || name=="probe";}
    int choose(const Table& t, const State& s, uint32_t tried, int last) const {
        bool longLink=extended(t,s.now);
        double range=(name=="wide"||longLink)?225.:R;
        auto all=candidates(t,s,name=="mutual",0,range);
        if(last>=0) {
            if(name=="expanded"||name=="mutual"||name=="greedy") return last;
            if(!guarded() && (t[last].echo&bit(s.u)) && !(probe()&&last==s.dst)) return last;
        }
        // One first attempt is allowed for the rostered destination, even if its
        // reverse HELLO was never decoded. No other unseen node can be selected.
        if(probe() && !(tried&bit(s.dst)) && len(s.goal-s.pos)<=R) return s.dst;
        if(!tried) for(auto& a:all) if(a.id==s.dst) return a.id;
        if(tried) {
            auto other=candidates(t,s,name=="mutual",tried,range);
            if(other.empty()) return last;
            if(!guarded()) {
                auto trusted=candidates(t,s,true,tried,range);
                if(!trusted.empty()) other=trusted;
            }
            all=other;
        }
        int best=-1;
        double high=-1e9;
        for(auto& a:all) {
            const auto& e=t[a.id];
            double val=0;
            if(name!="rule"&&name!="simple"&&name!="light"&&name!="greedy")
                for(auto& n:nets) val+=n.value(a.x,8.-s.elapsed)/nets.size();
            val+=.35*a.prior-.12*a.range2;
            if(name=="greedy") val=a.progress;
            if(guarded()) {
                bool mem=name!="noMemory"&&name!="fast";
                bool success=mem && e.ack>e.fail && s.now-e.ack<.35;
                bool failure=mem && e.fail>e.ack && s.now-e.fail<.35;
                if(failure) val-=5.;
                if(!a.mutual&&!success) val-=2.6;
                if(a.hops<=7) val+=1.2-.12*a.hops;
                // An overheard sink HELLO alone is weak evidence for the last hop.
                if(a.x[14] && a.hops!=1) val-=1.35;
                if(success) val+=.25;
                val-=.25*a.age;
            }
            if(val>high) { high=val; best=a.id; }
        }
        return best;
    }
};
}
