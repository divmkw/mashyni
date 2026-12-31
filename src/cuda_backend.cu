#include "meshyni/core.hpp"
#include <cuda_runtime.h>
namespace meshyni {
BackendInfo cuda_info() {
  int count=0;
  auto status=cudaGetDeviceCount(&count);
  if(status!=cudaSuccess) return {true,0,cudaGetErrorString(status)};
  return {true,count,count>0?"CUDA devices detected":"No CUDA device detected"};
}
}
