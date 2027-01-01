#include "resident_budget.hpp"
#include <cassert>
#include <iostream>
using namespace resident28;
int main(){
 Budget b{64*GiB,128*GiB,90*GiB,80*GiB,8*GiB,true};
 assert(allowance(b)==32*GiB);
 assert(fits(b,GiB,2*GiB));assert(!fits(b,3*GiB,2*GiB));
 b.reported=false;assert(allowance(b)==0);b.reported=true;
 b.availablePhysical=8*GiB;assert(allowance(b)==0);
 b.availablePhysical=64*GiB;b.heapUsage=79*GiB;assert(allowance(b)==0);
 b.heapUsage=8*GiB;b.availableCommit=16*GiB;assert(allowance(b)==16*GiB-128*GiB/10);
 float model[54],out[36];for(int i=0;i<54;i++)model[i]=float(i)+.25f;int ids[2]={2,0};
 assert(pack_geometry(out,36,model,3,ids,2));for(int c=0;c<18;c++){assert(out[c*2]==model[36+c]);assert(out[c*2+1]==model[c]);}
 assert(!pack_geometry(out,35,model,3,ids,2));ids[1]=3;assert(!pack_geometry(out,36,model,3,ids,2));
 std::cout<<"budget and block packing PASS\n";
}
