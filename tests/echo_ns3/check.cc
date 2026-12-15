#include "../../implementations/echo_ns3/policy.h"
#include <cassert>
#include <iomanip>
#include <iostream>
using namespace echo;
int main(int argc, char** argv){
    if(argc!=2) return 2;
    Table t{};
    State s{0,7,bit(0)|bit(1),{100,90,15},{3,1,0},{330,90,20},3.,2.,0};
    t[2]={2.875,-100,-100,{205,110,18},{6.,2.,1.},bit(0)|bit(7)|bit(4),39};
    t[3]={2.75,-100,-100,{174,80,10},{-3.,-1.,1.},bit(1)|bit(5),65};
    t[4]={1.8,-100,-100,{221,95,12},{4.,-2.,0.},bit(0)|bit(5),69};
    t[5]={.99,-100,-100,{101,90,15},{},bit(0),0}; // expired
    auto c=candidates(t,s,false);
    assert(c.size()==3 && candidates(t,s,true).size()==2);
    assert(advertise(t,s)==66 && candidates(t,s,false,bit(2)).size()==2);
    Policy p{"rescue",{}};
    std::ifstream in(argv[1],std::ios::binary);
    for(int i=0;i<5;i++){p.nets.emplace_back();p.nets.back().load(in);}
    std::cout<<std::setprecision(11);
    for(auto& a:c){
        for(auto f:a.x) std::cout<<f<<' ';
        for(auto& n:p.nets) std::cout<<n.value(a.x,6)<<' ';
        std::cout<<a.prior<<'\n';
    }
    assert(p.choose(t,s,0,-1)==2);
    assert(p.choose(t,s,bit(2),2)!=2);
    s.goal={150,90,15};
    assert(p.choose(t,s,0,-1)==7);
    p.name="noProbe";
    assert(p.choose(t,s,0,-1)!=7);
    p.name="expanded";
    assert(p.choose(t,s,bit(2),2)==2);
    assert(let({151,0,0},{})==0 && let({1,0,0},{})==60);
}
