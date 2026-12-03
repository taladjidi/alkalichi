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
  list(FILTER CPU_SOURCES EXCLUDE REGEX "(lu|eval)_avx2\\.cpp$")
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

# Fixed ISA baseline; x86_64 dispatch is added with the kernels.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
  if(APPLE)
    target_compile_options(_alkalichi_cpu PRIVATE -mcpu=apple-m1)
  else()
    target_compile_options(_alkalichi_cpu PRIVATE -march=armv8.2-a)
  endif()
endif()

# FFTW 3.3.11, static, for the tier-2 slab transforms (fft.cpp): links it into _alkalichi_cpu.
include(native/cpu/fftw.cmake)

install(TARGETS _alkalichi_cpu LIBRARY DESTINATION alkalichi)

# _alkalichi_cuda: the tier-2 slab solve on the GPU (native/cuda, alkalichi/cuda.py), float64.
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
  # The host tables and the thread pool of the CPU library, compiled in (no link to it).
  add_library(_alkalichi_cuda SHARED ${CUDA_SOURCES} native/cpu/slab_tables.cpp native/cpu/pool.cpp)
  set_target_properties(_alkalichi_cuda PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    CUDA_VISIBILITY_PRESET hidden
    CXX_STANDARD 20
    CUDA_STANDARD 20
    INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}")
  target_include_directories(_alkalichi_cuda PRIVATE native/include native/cpu)
  target_link_libraries(_alkalichi_cuda PRIVATE CUDA::cufft Threads::Threads)
  # --expt-relaxed-constexpr: std::swap and std::abs of native/cpu/small.h in device code.
  target_compile_options(_alkalichi_cuda PRIVATE -O3
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
  install(TARGETS _alkalichi_cuda LIBRARY DESTINATION alkalichi)
endif()
