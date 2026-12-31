#include "meshyni/core.hpp"
#include <iostream>
int main(){
  using namespace meshyni;
  constexpr Vec3 x{1,0,0}, y{0,1,0};
  static_assert(dot(x,y)==0);
  static_assert(cross(x,y).z==1);
  static_assert((x+y).x==1 && (x+y).y==1);
  auto gpu=cuda_info();
  if(version().empty() || gpu.device_count<0 || (!gpu.compiled && gpu.device_count!=0)) return 1;
  std::cout<<"Core contract passed\n"; return 0;
}
