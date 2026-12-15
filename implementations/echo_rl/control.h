// SPDX-License-Identifier: GPL-2.0-only
// Embedded in the ns-3 driver after Job. Alternatives are never queried during evaluation.
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <limits>
namespace learn {
constexpr int D=144;
using X=array<float,D>;
struct Net {
    X mean, scale;
    array<float,D*64> w;
    array<float,64> b;
    array<float,64*48> v;
    array<float,48> c;
    array<float,48*3> h;
    array<float,3> d;
    void load(std::istream& stream) {
        auto read=[&](auto& a){
            if(!stream.read(reinterpret_cast<char*>(a.data()),sizeof(float)*a.size()))
                throw std::runtime_error("truncated model");
            for(float q:a) if(!std::isfinite(q)) throw std::runtime_error("bad parameter");
        };
        read(mean);read(scale);read(w);read(b);read(v);read(c);read(h);read(d);
    }
    array<float,3> predict(X x) const {
        for(int i=0;i<D;i++) x[i]=std::clamp((x[i]-mean[i])*scale[i],-6.f,6.f);
        return Network::dense(Network::dense(Network::dense(x,w,b),v,c),h,d,false);
    }
};
struct Options {
    int alt=-1;
    X x{};
};
inline double recent(double dt){return std::clamp(1.-dt/.5,0.,1.);}
inline Options observe(const Table& t,const State& s,const Job& j,int v,int left,bool stuck,bool wide){
    auto pool=candidates(t,s,false,j.tried,wide?225.:R);
    Options o;
    double top=-1e6;
    const Action *first=nullptr,*next=nullptr;
    int mutual=0,routes=0,near=0,alternatives=0;
    double bestProgress=-1., bestValid=-1.;
    for(auto& a:pool){
        auto& e=t[a.id];
        if(a.mutual) mutual++;
        if(a.hops<8) routes++;
        if(a.x[23]) near++;
        if(a.id==v){first=&a;continue;}
        alternatives++;
        bestProgress=max(bestProgress,a.x[0]*1.);
        if(a.hops<8) bestValid=max(bestValid,a.x[0]*1.);
        // Alternative favours the most recent successful link with forward progress.
        double z=1.8*a.x[0]+.55*(a.hops<8)+.8*(a.hops==1)+.4*a.mutual+
                 1.7*recent(s.now-e.ack)-2.*recent(s.now-e.fail)-.35*a.age;
        if(z>top){top=z;next=&a;}
    }
    if(first) std::copy(first->x.begin(),first->x.end(),o.x.begin());
    if(next){
        o.alt=next->id;
        constexpr int idx[]={0,1,2,3,6,8,12,14,16,17,19,21,22,23,24,26,27,28,29,84,86};
        for(int k=0;k<21;k++) o.x[91+k]=next->x[idx[k]];
    }
    auto& e=t[v];auto& f=t[o.alt<0?v:o.alt];
    int stale=0,live=0,weak=0,failed=0,confirmed=0;
    for(auto& b:t) {
        if(s.now-b.time<.7){live++;weak+=!(b.echo&bit(s.u));}
        else if(s.now-b.time<1.6) stale++;
        failed+=s.now-b.fail<.35 && b.ack<b.fail;
        confirmed+=s.now-b.ack<.35 && b.ack>b.fail;
    }
    double dist=len(s.goal-s.pos);
    double extra[]={double(bool(first)),double(bool(next)),double(stuck),double(wide),
        s.elapsed/8.,(8.-s.elapsed)-dist/R,dist/R,double(j.attempts),double(left),
        double(s.back),double(j.prev<0),double(j.last==s.dst),double(j.bytes[5])/8.,
        recent(s.now-e.ack),recent(s.now-e.fail),recent(s.now-f.ack),recent(s.now-f.fail),
        double(e.ack>e.fail),double(f.ack>f.fail),double(mutual),double(routes),double(near),
        double(alternatives),bestProgress,bestValid,double(stale),double(live),double(weak),
        double(failed),double(confirmed),weak/double(max(1,live)),double((j.bytes[6]>>2)>0)};
    static_assert(std::size(extra)==D-112);
    std::copy_n(extra,D-112,o.x.begin()+112);
    return o;
}
struct Result {float delay=-1, frames=0, dup=0;};
struct Sample {
    X x{};
    array<Result,3> ret{};
    float seq=-1, step=0, chosen=0, mask=0;
};
static_assert(sizeof(Sample)==(D+13)*4);
struct Controller {
    std::string arm,logfile;
    int budget=1,pipeout=-1,childSeq=-1;
    bool active=false,train=false,forceRule=false,onlyMode=false,onlyRank=false,early=false;
    float margin=0;
    std::vector<Net> nets;
    array<int,K> target{},index{},tx{},dup{};
    array<Sample,K> records{};
    int decisions=0,changed=0,swapped=0,cast=0;
    void init(const std::string& name,int seed,int lim,const std::string& weights,
              const std::string& path,float cutoff){
        budget=lim; arm=name; margin=cutoff;
        if(lim<1||lim>2) throw std::runtime_error("bad limit");
        train=path!="-"; logfile=path;
        active=name=="mc"||name=="mode"||name=="rank"||name=="rule"||name=="early";
        forceRule=name=="rule"||name=="early";
        early=name=="early";onlyMode=name=="mode";onlyRank=name=="rank";
        if(!active && train) throw std::runtime_error("inactive training");
        if(active && !forceRule){
            std::ifstream in(weights,std::ios::binary);
            while(in.peek()!=EOF){nets.emplace_back();nets.back().load(in);}
            if(nets.empty()) throw std::runtime_error("missing MC model");
        }
        std::mt19937 pick(seed*4271u+53);
        for(int i=0;i<K;i++) target[i]=(i<2?0:pick()%6);
    }
    // A child inherits the current Wi-Fi state, pending events and every RNG stream.
    // It substitutes one action, resumes the normal policy and exits at the packet horizon.
    bool branch(int seq,int a){
        int fd[2];
        if(pipe(fd)!=0) throw std::runtime_error("pipe");
        pid_t pid=fork();
        if(pid<0) throw std::runtime_error("fork");
        if(!pid){close(fd[0]);pipeout=fd[1];childSeq=seq;return true;}
        close(fd[1]);
        auto& reward=records[seq].ret[a];
        auto n=read(fd[0],&reward,sizeof(Result));close(fd[0]);
        int status=0;
        if(waitpid(pid,&status,0)!=pid || status!=0 || n!=sizeof(Result))
            throw std::runtime_error("invalid rollout child");
        return false;
    }
    void settle(int seq,int64_t delay){
        Result ret{float(delay/1e6),float(tx[seq]),float(dup[seq])};
        if(childSeq==seq){
            auto sz=write(pipeout,&ret,sizeof(ret));close(pipeout);_exit(sz==sizeof(ret)?0:4);
        }
        auto& r=records[seq];
        if(r.seq>=0) r.ret[int(r.chosen)]=ret;
    }
    void dump(){
        if(!train) return;
        std::ofstream out(logfile,std::ios::binary);
        for(auto& r:records) if(r.seq>=0) out.write(reinterpret_cast<char*>(&r),sizeof(r));
        if(!out) throw std::runtime_error("rollout output");
    }
    // Only relay decisions with at least two executable actions are learned.
    // Action 0 = preferred unicast, 1 = alternative unicast, 2 = rescue.
    void decide(const Table& t,const State& s,const Job& j,int seq,int& v,bool& stuck,bool wide){
        int left=budget-(j.bytes[6]>>2);
        if(!active||j.returning||v<0||v==s.dst) return;
        Options o=observe(t,s,j,v,left,stuck,wide);
        int mask=1+(o.alt>=0?2:0)+(left>0?4:0);
        if(mask==1)return;
        int base=(left>0 && stuck)?2:0;
        int best=base;
        if(early && left>0 && !wide && o.x[26]<.5) best=2;
        if(!forceRule){
            array<float,3> q{};
            for(auto& n:nets){
                auto y=n.predict(o.x);
                for(int i=0;i<3;i++) q[i]+=y[i]/nets.size();
            }
            q[base]+=margin;
            for(int i=0;i<3;i++){
                if(!(mask&(1<<i)) || (onlyMode&&i==1) ||
                    (onlyRank && ((i==2)!=(base==2)))) continue;
                if(q[i]>q[best]) best=i;
            }
        }
        int k=index[seq]++;
        if(train && childSeq<0 && k==target[seq] && s.elapsed<12.){
            auto& r=records[seq];
            r.x=o.x;r.seq=seq;r.chosen=best;r.step=k;r.mask=mask;
            for(int i=0;i<3;i++) if((mask&(1<<i))&&i!=best&&branch(seq,i)){
                best=i;break;
            }
        }
        decisions++; changed+=base!=best; swapped+=best==1; cast+=best==2;
        if(best==1) v=o.alt;
        stuck=best==2;
    }
};
} // namespace learn
