cmake_minimum_required(VERSION 3.26)
project(alkalichi LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter REQUIRED)
find_package(Threads REQUIRED)

# jax ships the XLA FFI headers; native/cpu/ffi.cpp includes them.
execute_process(
  COMMAND ${Python_EXECUTABLE} -c "import jax.ffi; print(jax.ffi.include_dir())"
  OUTPUT_VARIABLE JAX_INCLUDE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)

file(GLOB CPU_SOURCES CONFIGURE_DEPENDS native/cpu/*.cpp)
if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  list(FILTER CPU_SOURCES EXCLUDE REGEX "(lu|eval|columns)_avx2\\.cpp$")
endif()
add_library(_alkalichi_cpu SHARED ${CPU_SOURCES})
set_target_properties(_alkalichi_cpu PROPERTIES
  PREFIX ""
  CXX_VISIBILITY_PRESET hidden
  CXX_STANDARD 20)
target_include_directories(_alkalichi_cpu PRIVATE native/include ${JAX_INCLUDE_DIR})
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_definitions(_alkalichi_cpu PRIVATE AK_HAVE_AVX2)
endif()
target_link_libraries(_alkalichi_cpu PRIVATE Threads::Threads)
target_compile_options(_alkalichi_cpu PRIVATE -O3 -fno-math-errno -ffp-contract=fast)
# eval*.cpp: the Omega evaluation of ak_table (N4). eval.cpp measured 1.53x with these flags, error
# unchanged (09c84a4, before eval_avx2.cpp existed); eval_avx2.cpp takes them untimed.
set_source_files_properties(native/cpu/eval.cpp native/cpu/eval_avx2.cpp PROPERTIES COMPILE_OPTIONS
  "-fno-signed-zeros;-fno-trapping-math;-fassociative-math;-freciprocal-math")

# ISA baseline; AVX2 kernels are dispatched at run time (isa.h).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  if(APPLE)
    target_compile_options(_alkalichi_cpu PRIVATE -mcpu=apple-m1)
  else()
    target_compile_options(_alkalichi_cpu PRIVATE -march=armv8.2-a)
  endif()
endif()

# FFTW 3.3.11, static, for the tier-2 slab's transforms (fft.cpp, columns.cpp): links it into _alkalichi_cpu.
include(native/cpu/fftw.cmake)

install(TARGETS _alkalichi_cpu LIBRARY DESTINATION alkalichi)

# _alkalichi_cuda: the tier-2 slab solve on the GPU (native/cuda, alkalichi/cuda.py).
# Off unless ALKALICHI_CUDA is set: ALKALICHI_CUDA=1 uv sync (CUDACXX, CUDAHOSTCXX and CUDAARCHS
# pick nvcc, its host compiler and the architectures; CUDAARCHS defaults to the build machine's).
# Keep ALKALICHI_CUDA, CUDACXX and CUDAHOSTCXX exported for every later uv run, or use
# uv run --no-sync: uv run rebuilds when ALKALICHI_CUDA changes and drops this library without it.
option(ALKALICHI_CUDA "Build the CUDA tier-2 slab library (needs the CUDA toolkit)" "$ENV{ALKALICHI_CUDA}")
if(ALKALICHI_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  file(GLOB CUDA_SOURCES CONFIGURE_DEPENDS native/cuda/*.cu)
  # The host tables, the HODLR factors and product and the thread pool of the CPU library,
  # compiled in (no link to it); the radial solve's coarse block is inverted by cuBLAS.
  add_library(_alkalichi_cuda SHARED ${CUDA_SOURCES} native/cpu/slab_tables.cpp native/cpu/pool.cpp
              native/cpu/hierarchical.cpp native/cpu/radial_host.cpp)
  set_target_properties(_alkalichi_cuda PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden
    CXX_STANDARD 20
    CUDA_STANDARD 20
    INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  target_include_directories(_alkalichi_cuda PRIVATE native/include native/cpu)
  target_link_libraries(_alkalichi_cuda PRIVATE CUDA::cufft CUDA::cublas Threads::Threads)
  # --expt-relaxed-constexpr: std::swap and std::abs of native/cpu/small.h in device code.
  target_compile_options(_alkalichi_cuda PRIVATE -O3
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  install(TARGETS _alkalichi_cuda LIBRARY DESTINATION alkalichi)
endif()

# _alkalichi_metal: the tier-2 slab solve on the Apple GPU (native/metal, alkalichi/metal.py), float32
# certified in float64 by the CPU library. On by default on Apple, as NLSE builds its Metal library
# there; ALKALICHI_METAL=0 uv sync builds without it. VkFFT is downloaded by the build (vkfft.cmake).
if(APPLE)
  set(ALKALICHI_METAL_DEFAULT ON)
else()
  set(ALKALICHI_METAL_DEFAULT OFF)
endif()
if(DEFINED ENV{ALKALICHI_METAL})
  set(ALKALICHI_METAL_DEFAULT "$ENV{ALKALICHI_METAL}")
endif()
option(ALKALICHI_METAL "Build the Metal tier-2 slab library (Apple only)" ${ALKALICHI_METAL_DEFAULT})
if(ALKALICHI_METAL)
  include(native/metal/vkfft.cmake)
  # slab.metal, embedded as a string and compiled at run time: no Metal toolchain at build time.
  # radial.metal is appended: its kernels use slab.metal's helpers.
  file(READ native/metal/slab.metal ALKALICHI_METAL_KERNELS_SOURCE)
  file(READ native/metal/radial.metal ALKALICHI_METAL_RADIAL_SOURCE)
  string(APPEND ALKALICHI_METAL_KERNELS_SOURCE "${ALKALICHI_METAL_RADIAL_SOURCE}")
  # lit_fft.metal: a string of its own, compiled per box size.
  file(READ native/metal/lit_fft.metal ALKALICHI_METAL_LIT_SOURCE)
  configure_file(native/metal/kernels_source.h.in ${CMAKE_CURRENT_BINARY_DIR}/kernels_source.h @ONLY)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
               ${CMAKE_CURRENT_SOURCE_DIR}/native/metal/slab.metal
               ${CMAKE_CURRENT_SOURCE_DIR}/native/metal/radial.metal
               ${CMAKE_CURRENT_SOURCE_DIR}/native/metal/lit_fft.metal)
  # The host tables, the HODLR product and the thread pool of the CPU library, compiled in (no
  # link to it); the radial solve's coarse block is factored by Accelerate's LAPACK.
  add_library(_alkalichi_metal SHARED native/metal/slab.cpp native/metal/solve.cpp native/metal/fine.cpp
              native/metal/radial.cpp native/metal/lit_fft.cpp native/cpu/slab_tables.cpp native/cpu/hierarchical.cpp
              native/cpu/radial_host.cpp native/cpu/pool.cpp)
  add_dependencies(_alkalichi_metal alkalichi_vkfft_source)
  set_target_properties(_alkalichi_metal PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    CXX_STANDARD 20)
  target_include_directories(_alkalichi_metal PRIVATE native/include native/cpu ${CMAKE_CURRENT_BINARY_DIR})
  target_include_directories(_alkalichi_metal SYSTEM PRIVATE
    ${ALKALICHI_VKFFT_SOURCE}/vkFFT ${ALKALICHI_VKFFT_SOURCE}/metal-cpp)
  target_compile_definitions(_alkalichi_metal PRIVATE VKFFT_BACKEND=5)
  target_compile_options(_alkalichi_metal PRIVATE -O3 -Wno-deprecated-declarations)
  target_link_libraries(_alkalichi_metal PRIVATE Threads::Threads "-framework Foundation"
    "-framework Metal" "-framework QuartzCore" "-framework Accelerate")
  # metal-cpp marks its symbols for export; only the C ABI leaves the library.
  target_link_options(_alkalichi_metal PRIVATE
    "LINKER:-exported_symbols_list,${CMAKE_CURRENT_SOURCE_DIR}/native/metal/exports.txt")
  install(TARGETS _alkalichi_metal LIBRARY DESTINATION alkalichi)
  install(FILES ${ALKALICHI_VKFFT_SOURCE}/LICENSE DESTINATION alkalichi RENAME LICENSE.VkFFT)
  install(FILES ${ALKALICHI_VKFFT_SOURCE}/metal-cpp/LICENSE.txt DESTINATION alkalichi
          RENAME LICENSE.metal-cpp)
endif()
