#include "camera21.hpp"
#include "temporal.hpp"
#include <iostream>
int main(int argc,char**argv){using namespace cps19;try{
 req(argc==2,"usage test_stage30_input <official scene directory>");
 std::filesystem::path p=argv[1];auto m=model(p/"cps_export.npz",true);auto c=camera(p/"cameras.json",0,true);
 std::cout<<"model "<<m.npz_sha<<" points "<<m.n<<"\nG "<<hash(m.G)<<"\nC "<<hash(m.C)<<"\nO "<<hash(m.O)<<"\ncamera "<<c.second<<"\nfixed path "<<stage21_camera_path_sha(c.first,false)<<"\nmoving path "<<stage21_camera_path_sha(c.first,true)<<"\nGT "<<file_sha256(p/"cam00_rgb_1352x1014.npy")<<"\n";
 Ground ground(p/"cam00_rgb_1352x1014.npy");auto bins=temporal21::reference(m);std::cout<<"temporal "<<hash(bins.idx)<<" max "<<*std::max_element(bins.len.begin(),bins.len.end())<<"\n";
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}return 0;}
