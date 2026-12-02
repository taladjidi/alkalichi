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
# eval*.cpp: the Omega evaluation of ak_table (N4); measured 1.53x with these flags, error unchanged.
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
