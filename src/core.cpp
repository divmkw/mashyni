#include "meshyni/core.hpp"
namespace meshyni {
std::string_view version() noexcept { return MESHYNI_VERSION; }
#if !MESHYNI_HAS_CUDA
BackendInfo cuda_info() {
  return {false, 0, "CUDA backend not compiled; CUDA toolkit/compiler required."};
}
#endif
}
