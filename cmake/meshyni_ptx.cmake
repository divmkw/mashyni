# Freestanding Clang CUDA-to-PTX path. No toolkit or CUDA system headers needed.
# The NVIDIA driver JIT compiles the embedded PTX at runtime.
option(MESHYNI_ENABLE_DRIVER_PTX "Build the native CUDA driver path tracer using Clang NVPTX" ${MESHYNI_ENABLE_CUDA})
set(MESHYNI_PTX_ARCH "sm_75" CACHE STRING "Architecture for the embedded CUDA PTX kernel")
target_link_libraries(meshyni_core PRIVATE ${CMAKE_DL_LIBS})
set(MESHYNI_PTX_OK OFF)
if(MESHYNI_ENABLE_DRIVER_PTX AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  if(NOT MESHYNI_PTX_ARCH MATCHES "^sm_[0-9]+$")
    message(FATAL_ERROR "Invalid MESHYNI_PTX_ARCH; expected sm_75 or similar")
  endif()
  find_program(MESHYNI_PTX_CLANG NAMES clang++)
  if(MESHYNI_PTX_CLANG)
    # Test actual target emission, not merely a compiler name.
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/meshyni_ptx_probe.cu"
      "extern \"C\" __attribute__((global)) void probe(int* p){*p=42;}\n")
    execute_process(COMMAND "${MESHYNI_PTX_CLANG}" -x cuda --cuda-device-only
      -nocudalib -nocudainc "--cuda-gpu-arch=${MESHYNI_PTX_ARCH}"
      -S "${CMAKE_CURRENT_BINARY_DIR}/meshyni_ptx_probe.cu" -o "${CMAKE_CURRENT_BINARY_DIR}/meshyni_ptx_probe.ptx"
      RESULT_VARIABLE MESHYNI_PTX_PROBE_RESULT ERROR_VARIABLE MESHYNI_PTX_PROBE_ERR)
    if(MESHYNI_PTX_PROBE_RESULT STREQUAL "0")
      set(MESHYNI_PTX_OK ON)
    else()
      message(STATUS "Clang PTX compiler probe unavailable: ${MESHYNI_PTX_PROBE_ERR}")
    endif()
  endif()
endif()
if(MESHYNI_PTX_OK)
  set(PTX_FILE "${CMAKE_CURRENT_BINARY_DIR}/meshyni_pathtrace.ptx")
  set(PTX_HEADER "${CMAKE_CURRENT_BINARY_DIR}/meshyni_cuda_ptx.inc")
  add_custom_command(OUTPUT "${PTX_HEADER}"
    COMMAND "${MESHYNI_PTX_CLANG}" -x cuda --cuda-device-only -nocudainc -nocudalib
      "--cuda-gpu-arch=${MESHYNI_PTX_ARCH}" -std=c++17 -O2 -ffp-contract=off
      "-I${CMAKE_CURRENT_SOURCE_DIR}/include" -S
      "${CMAKE_CURRENT_SOURCE_DIR}/src/pathtrace_kernel.cu" -o "${PTX_FILE}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${PTX_FILE}" "-DOUTPUT=${PTX_HEADER}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ptx.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/pathtrace_kernel.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_trace_shared.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_sampling.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_types.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_brdf.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_layered.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_softlight.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ptx.cmake"
    VERBATIM)

  # Separate module so default/fallback rendering never JIT-compiles the opaque variant.
  set(OPAQUE_PTX_FILE "${CMAKE_CURRENT_BINARY_DIR}/meshyni_pathtrace_opaque.ptx")
  set(OPAQUE_PTX_HEADER "${CMAKE_CURRENT_BINARY_DIR}/meshyni_cuda_opaque_ptx.inc")
  add_custom_command(OUTPUT "${OPAQUE_PTX_HEADER}"
    COMMAND "${MESHYNI_PTX_CLANG}" -x cuda --cuda-device-only -nocudainc -nocudalib
      "--cuda-gpu-arch=${MESHYNI_PTX_ARCH}" -std=c++17 -O2 -ffp-contract=off
      -DMESHYNI_OPAQUE_ISOTROPIC_KERNEL=1 "-I${CMAKE_CURRENT_SOURCE_DIR}/include" -S
      "${CMAKE_CURRENT_SOURCE_DIR}/src/pathtrace_kernel.cu" -o "${OPAQUE_PTX_FILE}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${OPAQUE_PTX_FILE}" "-DOUTPUT=${OPAQUE_PTX_HEADER}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ptx.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/pathtrace_kernel.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_trace_shared.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_sampling.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_types.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_brdf.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_layered.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_softlight.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ptx.cmake"
    VERBATIM)
  target_sources(meshyni_core PRIVATE "${OPAQUE_PTX_HEADER}")

  set(PHYSICS_PTX_FILE "${CMAKE_CURRENT_BINARY_DIR}/meshyni_physics.ptx")
  set(PHYSICS_PTX_HEADER "${CMAKE_CURRENT_BINARY_DIR}/meshyni_physics_ptx.inc")
  add_custom_command(OUTPUT "${PHYSICS_PTX_HEADER}"
    COMMAND "${MESHYNI_PTX_CLANG}" -x cuda --cuda-device-only -nocudainc -nocudalib
      "--cuda-gpu-arch=${MESHYNI_PTX_ARCH}" -std=c++17 -O2 -ffp-contract=off
      "-I${CMAKE_CURRENT_SOURCE_DIR}/include" -S
      "${CMAKE_CURRENT_SOURCE_DIR}/src/physics_kernel.cu" -o "${PHYSICS_PTX_FILE}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=${PHYSICS_PTX_FILE}" "-DOUTPUT=${PHYSICS_PTX_HEADER}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ptx.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/physics_kernel.cu"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/physics_cuda.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ptx.cmake"
    VERBATIM)

  foreach(P37_STAGE raster denoise)
    set(P37_PTX_FILE "${CMAKE_CURRENT_BINARY_DIR}/meshyni_${P37_STAGE}.ptx")
    set(P37_PTX_HEADER "${CMAKE_CURRENT_BINARY_DIR}/meshyni_${P37_STAGE}_ptx.inc")
    add_custom_command(OUTPUT "${P37_PTX_HEADER}"
      COMMAND "${MESHYNI_PTX_CLANG}" -x cuda --cuda-device-only -nocudainc -nocudalib
        "--cuda-gpu-arch=${MESHYNI_PTX_ARCH}" -std=c++17 -O2 -ffp-contract=off
        "-I${CMAKE_CURRENT_SOURCE_DIR}/include" -S
        "${CMAKE_CURRENT_SOURCE_DIR}/src/${P37_STAGE}_kernel.cu" -o "${P37_PTX_FILE}"
      COMMAND "${CMAKE_COMMAND}" "-DINPUT=${P37_PTX_FILE}" "-DOUTPUT=${P37_PTX_HEADER}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ptx.cmake"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/${P37_STAGE}_kernel.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_types.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_trace_shared.hpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_sampling.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_brdf.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/rt_layered.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/meshyni/raster.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_ptx.cmake"
      VERBATIM)
    target_sources(meshyni_core PRIVATE "${P37_PTX_HEADER}")
  endforeach()
  target_sources(meshyni_core PRIVATE "${PTX_HEADER}" "${PHYSICS_PTX_HEADER}")
  target_include_directories(meshyni_core PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(meshyni_core PRIVATE
    MESHYNI_HAS_PTX=1
    MESHYNI_HAS_PHYSICS_PTX=1
    MESHYNI_HAS_RASTER_PTX=1
    MESHYNI_HAS_DENOISE_PTX=1
    "MESHYNI_PTX_ARCH=\"${MESHYNI_PTX_ARCH}\"")
  message(STATUS "Meshyni native CUDA pathtracer + physics: Clang driver PTX ${MESHYNI_PTX_ARCH}")
else()
  target_compile_definitions(meshyni_core PRIVATE
    MESHYNI_HAS_PTX=0
    MESHYNI_HAS_PHYSICS_PTX=0
    MESHYNI_HAS_RASTER_PTX=0
    MESHYNI_HAS_DENOISE_PTX=0)
  message(STATUS "Meshyni native CUDA pathtracer + physics disabled/unavailable (CPU remains available)")
endif()
