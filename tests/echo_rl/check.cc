// Standalone inference check against archived simulator states.
#include "../../implementations/echo_ns3/policy.h"
#include <iomanip>
#include <iostream>
#include <random>
using namespace echo;
constexpr int K=12;
struct Job {array<uint8_t,547> bytes; int prev,last,attempts; uint32_t tried; bool returning;};
#include "../../implementations/echo_rl/control.h"
int main(int argc,char** argv){
    if(argc!=3)return 2;
    std::ifstream models(argv[1],std::ios::binary), samples(argv[2],std::ios::binary);
    std::array<learn::Net,5> ns;
    for(auto& n:ns) n.load(models);
    for(int i=0;i<24;++i){
        std::array<float,160> row;
        if(!samples.read(reinterpret_cast<char*>(row.data()),sizeof(row)))return 3;
        learn::X x;
        std::copy_n(row.begin()+3,learn::D,x.begin());
        for(auto& n:ns)for(auto y:n.predict(x)) std::cout<<std::setprecision(11)<<y<<' ';
        std::cout<<'\n';
    }
}
