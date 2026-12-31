// Freestanding CUDA translation unit for Phase 4 particle/constraint physics.
#define MESHYNI_FREESTANDING_CUDA 1
#define MESHYNI_HD __attribute__((device)) inline

static MESHYNI_HD float sqrtf(float x) {
    float r;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
static MESHYNI_HD float fabsf(float x) {
    float r;
    asm("abs.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
static MESHYNI_HD float fminf(float a, float b) {
    float r;
    asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
static MESHYNI_HD float fmaxf(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}
static MESHYNI_HD unsigned global_thread_id() {
    unsigned thread, block, blocksize;
    asm("mov.u32 %0, %%tid.x;" : "=r"(thread));
    asm("mov.u32 %0, %%ctaid.x;" : "=r"(block));
    asm("mov.u32 %0, %%ntid.x;" : "=r"(blocksize));
    return block * blocksize + thread;
}

#include "meshyni/physics_cuda.hpp"

using namespace meshyni::physics::cuda;

extern "C" __attribute__((global))
void meshyni_physics_predict_kernel(SimView* view, const StepParams* params, float dt_sub, int start, int count) {
    const unsigned i = global_thread_id();
    if (i >= static_cast<unsigned>(count)) return;
    step_particle_predict(*view, *params, dt_sub, start + static_cast<int>(i));
}

extern "C" __attribute__((global))
void meshyni_physics_clear_lambdas_kernel(SimView* view, int start, int count) {
    const unsigned i = global_thread_id();
    if (i >= static_cast<unsigned>(count)) return;
    step_clear_lambda(*view, start + static_cast<int>(i));
}

extern "C" __attribute__((global))
void meshyni_physics_solve_constraints_kernel(SimView* view, float inv_dt2, float relaxation, int start, int count) {
    const unsigned i = global_thread_id();
    if (i >= static_cast<unsigned>(count)) return;
    step_constraint_solve(*view, inv_dt2, relaxation, start + static_cast<int>(i));
}

extern "C" __attribute__((global))
void meshyni_physics_apply_constraints_kernel(SimView* view, int start, int count) {
    const unsigned i = global_thread_id();
    if (i >= static_cast<unsigned>(count)) return;
    step_particle_apply_constraints(*view, start + static_cast<int>(i));
}

extern "C" __attribute__((global))
void meshyni_physics_collide_finalize_kernel(SimView* view, const StepParams* params, float dt_sub, int start, int count) {
    const unsigned i = global_thread_id();
    if (i >= static_cast<unsigned>(count)) return;
    step_particle_collide_finalize(*view, *params, dt_sub, start + static_cast<int>(i));
}
