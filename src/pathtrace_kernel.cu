// Freestanding CUDA translation unit; only the kernel and portable math.
#define MESHYNI_FREESTANDING_CUDA 1
#define MESHYNI_HD __attribute__((device)) inline
// PTX elementary math: sqrt is correctly rounded; the sine and cosine
// approximations accept [0, 2pi] from the shared BRDF sampler. No libdevice.
static MESHYNI_HD float sqrtf(float x) {
    float r; asm("sqrt.rn.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
static MESHYNI_HD float fabsf(float x) {
    float r; asm("abs.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
static MESHYNI_HD float fminf(float a,float b) {
    float r; asm("min.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b)); return r;
}
static MESHYNI_HD float fmaxf(float a,float b) {
    float r; asm("max.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b)); return r;
}
static MESHYNI_HD float floorf(float x) {
    float r; asm("cvt.rmi.f32.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
static MESHYNI_HD float sinf(float x) {
    float r; asm("sin.approx.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
static MESHYNI_HD float cosf(float x) {
    float r; asm("cos.approx.f32 %0, %1;":"=f"(r):"f"(x)); return r;
}
#include "meshyni/rt_trace_shared.hpp"

using namespace meshyni::rt;
// Emit two independent modules; load/JIT only the variant the host actually dispatches.
#if defined(MESHYNI_OPAQUE_ISOTROPIC_KERNEL)
#define MESHYNI_KERNEL_ENTRY meshyni_trace_opaque_isotropic_kernel
constexpr bool opaque_isotropic=true;
#else
#define MESHYNI_KERNEL_ENTRY meshyni_trace_kernel
constexpr bool opaque_isotropic=false;
#endif
extern "C" __attribute__((global))
void MESHYNI_KERNEL_ENTRY(const View* v, const Params* params, F3* output, int start, int count) {
    unsigned thread,block,blocksize;
    asm("mov.u32 %0, %%tid.x;":"=r"(thread));
    asm("mov.u32 %0, %%ctaid.x;":"=r"(block));
    asm("mov.u32 %0, %%ntid.x;":"=r"(blocksize));
    const unsigned i=block*blocksize+thread;
    if(i>=static_cast<unsigned>(count)) return;
    const int pixel=start+static_cast<int>(i);
    const Params p=*params;
    output[pixel]=trace_pixel<opaque_isotropic>(*v,p,pixel%p.width,pixel/p.width);
}
