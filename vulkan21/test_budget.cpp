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
 std::cout<<"budget policy 8 assertions PASS\n";
}
