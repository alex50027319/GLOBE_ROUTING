// SwitchGLOBE ns-3 adaptation. Normal head retrained on the published NPZ labels.
// The local arm sees only its own HELLO cache. SG-Now is a separate privileged diagnostic.
#pragma once
namespace sg {
template<size_t n> using A=array<float,n>;
struct Student {
    A<9> p;
    A<3> n;
    A<21*64> e1; A<64> b1;
    A<64*64> e2; A<64> b2;
    A<128*64> score; A<64> bs;
    A<64> out; A<1> bo;
    A<76*64> drop; A<64> bd;
    A<64> dropOut; A<1> bdo;
};
static_assert(sizeof(Student)==75576);
struct C {
    int v;
    A<21> feat{};
    float prog,binary,degree,margin,life,onward,danger;
    float normal=0,predictive=0;
};
struct Model {
    bool active=false,plus=false,oracle=false;
    array<Student,5> nets;
    void load(const char* path){
        std::ifstream file(path,std::ios::binary);
        if(!file.read(reinterpret_cast<char*>(nets.data()),sizeof(nets)) || file.peek()!=EOF)
            throw std::runtime_error("bad SwitchGLOBE model");
        active=true;
    }
    int choose(const Table& t,const State& s,const Job& j,int fallback,uint32_t accessible) const {
        if(plus && fallback==s.dst)return fallback;
        auto f=[](double a){return static_cast<float>(a);};
        Vector goal=s.goal-s.pos;
        A<12> shared={f(s.pos.x/480),f(s.pos.y/480),f(s.vel.x/30),f(s.vel.y/30),0,0,
            f(goal.x/480),f(goal.y/480),1-j.bytes[5]/16.f,j.bytes[5]/16.f,0,0};
        std::vector<C> items;
        for(int v=0;v<N;v++){
            const auto &e=t[v];
            if(!((accessible>>v)&1) || (s.seen&bit(v)) || (j.tried&bit(v)) || s.now-e.time>2.)continue;
            Vector pv=e.p+(s.now-e.time)*e.vel;
            Vector x=pv-s.pos;
            double range=plus && fallback==v?225.:R;
            if(len(x)>range) continue;
            C a{};
            a.v=v;
            std::copy(shared.begin(),shared.end(),a.feat.begin());
            A<9> feat={f(x.x/480),f(x.y/480),f(e.vel.x/30),f(e.vel.y/30),0,float(v==s.dst),1,f(len(x)/R),1};
            std::copy(feat.begin(),feat.end(),a.feat.begin()+12);
            a.prog=f((len(goal)-len(goal-x))/480.);
            a.margin=f(std::max(0.,1-len(x)/R));
            a.life=f(min(1.,let(x,e.vel-s.vel)/12.));
            uint32_t exits=e.echo & ~s.seen & ~bit(v);
            a.binary=(v==s.dst || exits);
            a.degree=std::popcount(exits)/23.f;
            // Incoming HELLO lists proxy onward adjacency. If the position is
            // missing, only the cached route word attests to a durable exit.
            a.onward=(v==s.dst && !exits)?1.f:0.f;
            for(int k=0;k<N;k++) if(exits&bit(k)){
                const auto &w=t[k];
                if(s.now-w.time>2.){
                    if(!oracle && e.word && (e.word&31)==k)a.onward=max(a.onward,.20f);
                    continue;
                }
                auto y=w.p+(s.now-w.time)*w.vel-pv;
                a.onward=max(a.onward,f(min(1.,let(y,w.vel-e.vel)/12.)));
            }
            a.danger=max(0.f,.04f-a.margin)+max(0.f,.20f-a.life)+max(0.f,.20f-a.onward);
            items.push_back(a);
        }
        if(items.empty())return j.last;
        float drop=0;
        for(const Student& net:nets){
            A<64> pooled{};
            array<A<64>,N> encoded;
            for(auto& a:items){
                auto z=Network::dense(Network::dense(a.feat,net.e1,net.b1),net.e2,net.b2);
                encoded[a.v]=z;
                for(int i=0;i<64;i++)pooled[i]+=z[i]/items.size();
            }
            A<76> context{};
            std::copy(shared.begin(),shared.end(),context.begin());
            std::copy(pooled.begin(),pooled.end(),context.begin()+12);
            drop+=Network::dense(Network::dense(context,net.drop,net.bd),net.dropOut,net.bdo,false)[0];
            for(auto& a:items){
                A<128> mixed;
                std::copy_n(encoded[a.v].begin(),64,mixed.begin());
                std::copy_n(pooled.begin(),64,mixed.begin()+64);
                float residual=Network::dense(Network::dense(mixed,net.score,net.bs),net.out,net.bo,false)[0];
                a.normal+=residual+net.n[0]*a.prog+net.n[1]*a.binary+net.n[2]*a.degree;
                auto& p=net.p;
                a.predictive+=p[0]*a.prog+p[1]*a.binary+p[2]*a.degree+
                    p[8]*(p[3]*a.margin+p[4]*a.life+p[5]+p[6]*a.onward-p[7]*a.danger);
            }
        }
        auto& a=*std::max_element(items.begin(),items.end(),[](auto& x,auto& y){return x.normal<y.normal;});
        auto& p=*std::max_element(items.begin(),items.end(),[](auto& x,auto& y){return x.predictive<y.predictive;});
        float gain=p.margin+p.life+p.onward-a.margin-a.life-a.onward;
        bool sw=drop>a.normal || a.danger>.05f || (a.v!=p.v && gain>.10f && p.danger<a.danger);
        return sw?(p.predictive< -100.f?-1:p.v):a.v;
    }
};
}
