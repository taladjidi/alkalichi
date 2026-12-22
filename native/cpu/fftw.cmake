# Copied from NLSE_tangui native/cpu/fftw.cmake at 8d79b46 (GPL-3.0); double only, no threads.
# FFTW 3.3.11 (GPL-2.0-or-later, https://www.fftw.org/fftw3_doc/License-and-Copyright.html),
# built from its release tarball by its own configure: static, PIC, its symbols hidden, double
# precision, every SIMD flavour of the architecture compiled in and picked at run time. Linked
# into _alkalichi_cpu with the slab's row transforms (fft.cpp, columns.cpp). No FFTW threads: the slab
# runs single-threaded 1D plans on alkalichi's pool (native/cpu/pool.h).
#
# Built once per machine and key, at configure time, into a prefix kept between builds
# (ALKALICHI_FFTW_PREFIX), so that wheels built in fresh directories (CI, uv rebuilds) reuse it
# rather than rebuild FFTW each time. FFTW's configure needs a C compiler and make; the project
# enables only CXX. Without network, set ALKALICHI_FFTW_URL to a local copy of the tarball.
enable_language(C)
include(ProcessorCount)

# The release tarball and its SHA-256 (of https://www.fftw.org/fftw-3.3.11.tar.gz, whose
# published MD5 is 40ec8d0447d03b8f01f8c90aa77bd16f). A local path works too; the
# environment's ALKALICHI_FFTW_URL is the default.
if(DEFINED ENV{ALKALICHI_FFTW_URL})
  set(ALKALICHI_FFTW_URL_DEFAULT "$ENV{ALKALICHI_FFTW_URL}")
else()
  set(ALKALICHI_FFTW_URL_DEFAULT "https://www.fftw.org/fftw-3.3.11.tar.gz")
endif()
set(ALKALICHI_FFTW_URL "${ALKALICHI_FFTW_URL_DEFAULT}" CACHE STRING
    "FFTW 3.3.11 release tarball: URL or local path")
set(ALKALICHI_FFTW_SHA256 5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1)

# Where built FFTWs are kept, one directory per key: the environment's ALKALICHI_FFTW_PREFIX,
# else the user's cache directory.
if(DEFINED ENV{ALKALICHI_FFTW_PREFIX})
  set(ALKALICHI_FFTW_PREFIX_DEFAULT "$ENV{ALKALICHI_FFTW_PREFIX}")
elseif(APPLE)
  set(ALKALICHI_FFTW_PREFIX_DEFAULT "$ENV{HOME}/Library/Caches/alkalichi/fftw")
elseif(DEFINED ENV{XDG_CACHE_HOME})
  set(ALKALICHI_FFTW_PREFIX_DEFAULT "$ENV{XDG_CACHE_HOME}/alkalichi/fftw")
else()
  set(ALKALICHI_FFTW_PREFIX_DEFAULT "$ENV{HOME}/.cache/alkalichi/fftw")
endif()
set(ALKALICHI_FFTW_PREFIX "${ALKALICHI_FFTW_PREFIX_DEFAULT}" CACHE PATH
    "Directory the built FFTW libraries are kept in, one per key")

# Target architecture: CMAKE_OSX_ARCHITECTURES when set (passed to FFTW's compiler as -arch), else
# the processor. One configure builds one architecture's SIMD codelets: no universal build.
list(LENGTH CMAKE_OSX_ARCHITECTURES ALKALICHI_FFTW_N_ARCH)
if(ALKALICHI_FFTW_N_ARCH GREATER 1)
  message(FATAL_ERROR "FFTW: one architecture per build, got ${CMAKE_OSX_ARCHITECTURES}")
elseif(ALKALICHI_FFTW_N_ARCH EQUAL 1)
  set(ALKALICHI_FFTW_ARCH "${CMAKE_OSX_ARCHITECTURES}")
  set(ALKALICHI_FFTW_CC "${CMAKE_C_COMPILER} -arch ${CMAKE_OSX_ARCHITECTURES}")
else()
  set(ALKALICHI_FFTW_ARCH "${CMAKE_SYSTEM_PROCESSOR}")
  set(ALKALICHI_FFTW_CC "${CMAKE_C_COMPILER}")
endif()

# SIMD codelets compiled in, by architecture. FFTW chooses among them at run time (cpuid on
# x86); NEON is part of every arm64 core.
if(ALKALICHI_FFTW_ARCH MATCHES "^(x86_64|AMD64|amd64)$")
  set(ALKALICHI_FFTW_SIMD --enable-sse2 --enable-avx --enable-avx2)
elseif(ALKALICHI_FFTW_ARCH MATCHES "^(arm64|aarch64)$")
  set(ALKALICHI_FFTW_SIMD --enable-neon)
else()
  message(FATAL_ERROR "FFTW: no SIMD set for ${ALKALICHI_FFTW_ARCH}")
endif()
set(ALKALICHI_FFTW_OPTIONS --disable-shared --enable-static --with-pic --disable-fortran
    --disable-doc ${ALKALICHI_FFTW_SIMD})
set(ALKALICHI_FFTW_CPPFLAGS -fvisibility=hidden)

# The key: everything the library depends on. Another tarball, option, compiler or target
# builds into a directory of its own; the compiler by name and version, not path.
string(SHA256 ALKALICHI_FFTW_KEY_HASH
  "${ALKALICHI_FFTW_SHA256};${ALKALICHI_FFTW_OPTIONS};${ALKALICHI_FFTW_CPPFLAGS};\
$ENV{CFLAGS};${CMAKE_C_COMPILER_ID};${CMAKE_C_COMPILER_VERSION};${CMAKE_OSX_ARCHITECTURES};\
${CMAKE_OSX_DEPLOYMENT_TARGET};${CMAKE_OSX_SYSROOT}")
string(SUBSTRING "${ALKALICHI_FFTW_KEY_HASH}" 0 16 ALKALICHI_FFTW_KEY_HASH)
set(ALKALICHI_FFTW_HOME "${ALKALICHI_FFTW_PREFIX}/fftw-3.3.11-${CMAKE_SYSTEM_NAME}-\
${ALKALICHI_FFTW_ARCH}-${ALKALICHI_FFTW_KEY_HASH}")
set(ALKALICHI_FFTW_STAMP "${ALKALICHI_FFTW_HOME}/alkalichi-fftw.stamp")

ProcessorCount(ALKALICHI_FFTW_JOBS)
if(ALKALICHI_FFTW_JOBS EQUAL 0)
  set(ALKALICHI_FFTW_JOBS 1)
else()
  # ProcessorCount found the count.
endif()

# Runs one build step, its output in LOG; a failure stops the configure.
function(alkalichi_fftw_run LOG)
  execute_process(COMMAND ${ARGN} RESULT_VARIABLE result OUTPUT_FILE "${LOG}"
                  ERROR_FILE "${LOG}.err")
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "FFTW: `${ARGN}` failed (${result}); see ${LOG} and ${LOG}.err")
  else()
    # the step succeeded
  endif()
endfunction()

# Puts the tarball at TARBALL, checked against ALKALICHI_FFTW_SHA256.
function(alkalichi_fftw_fetch TARBALL)
  if(EXISTS "${ALKALICHI_FFTW_URL}")
    file(COPY_FILE "${ALKALICHI_FFTW_URL}" "${TARBALL}")
  else()
    file(DOWNLOAD "${ALKALICHI_FFTW_URL}" "${TARBALL}" STATUS status)
    list(GET status 0 code)
    if(NOT code EQUAL 0)
      message(FATAL_ERROR "FFTW: downloading ${ALKALICHI_FFTW_URL} failed: ${status}. Set "
              "ALKALICHI_FFTW_URL to a local copy of fftw-3.3.11.tar.gz, or "
              "ALKALICHI_FFTW_PREFIX to a directory holding a built key "
              "(docs/contributing.md).")
    else()
      # downloaded
    endif()
  endif()
  file(SHA256 "${TARBALL}" found)
  if(NOT found STREQUAL ALKALICHI_FFTW_SHA256)
    message(FATAL_ERROR
            "FFTW: ${ALKALICHI_FFTW_URL} has SHA-256 ${found}, not ${ALKALICHI_FFTW_SHA256}")
  else()
    # the release tarball
  endif()
endfunction()

# Configures, builds and installs double precision from WORK's source into WORK/home.
function(alkalichi_fftw_build WORK)
  set(build "${WORK}/build-double")
  file(MAKE_DIRECTORY "${build}" "${WORK}/home")
  message(STATUS "FFTW: building double precision, once for this key (a few minutes)")
  alkalichi_fftw_run("${build}/configure.log" ${CMAKE_COMMAND} -E chdir "${build}"
    "${WORK}/fftw-3.3.11/configure" "--prefix=${WORK}/home" ${ALKALICHI_FFTW_OPTIONS}
    "CC=${ALKALICHI_FFTW_CC}" "CPPFLAGS=${ALKALICHI_FFTW_CPPFLAGS}")
  alkalichi_fftw_run("${build}/make.log" make -C "${build}" -j${ALKALICHI_FFTW_JOBS})
  alkalichi_fftw_run("${build}/install.log" make -C "${build}" install)
endfunction()

# Builds in a scratch directory beside ALKALICHI_FFTW_HOME, then renames it into place: a build
# killed midway leaves no half-built key.
function(alkalichi_fftw_publish)
  string(RANDOM LENGTH 12 token)
  set(work "${ALKALICHI_FFTW_PREFIX}/.build-${token}")
  file(MAKE_DIRECTORY "${work}")
  alkalichi_fftw_fetch("${work}/fftw-3.3.11.tar.gz")
  file(ARCHIVE_EXTRACT INPUT "${work}/fftw-3.3.11.tar.gz" DESTINATION "${work}")
  alkalichi_fftw_build("${work}")
  file(COPY_FILE "${work}/fftw-3.3.11/COPYING" "${work}/home/COPYING")
  file(WRITE "${work}/home/alkalichi-fftw.stamp" "${ALKALICHI_FFTW_URL}\n")
  file(RENAME "${work}/home" "${ALKALICHI_FFTW_HOME}")
  file(REMOVE_RECURSE "${work}")
endfunction()

file(MAKE_DIRECTORY "${ALKALICHI_FFTW_PREFIX}")
file(LOCK "${ALKALICHI_FFTW_HOME}.lock" GUARD FILE TIMEOUT 3600 RESULT_VARIABLE locked)
if(NOT locked EQUAL 0)
  message(FATAL_ERROR "FFTW: could not lock ${ALKALICHI_FFTW_HOME}.lock: ${locked}")
elseif(EXISTS "${ALKALICHI_FFTW_STAMP}")
  message(STATUS "FFTW: reusing ${ALKALICHI_FFTW_HOME}")
else()
  file(REMOVE_RECURSE "${ALKALICHI_FFTW_HOME}")  # no stamp: not one this file published
  alkalichi_fftw_publish()
endif()
file(LOCK "${ALKALICHI_FFTW_HOME}.lock" RELEASE)

add_library(alkalichi_fftw3 STATIC IMPORTED)
set_target_properties(alkalichi_fftw3 PROPERTIES
  IMPORTED_LOCATION "${ALKALICHI_FFTW_HOME}/lib/libfftw3.a"
  INTERFACE_INCLUDE_DIRECTORIES "${ALKALICHI_FFTW_HOME}/include")

# fft.cpp is in the CPU_SOURCES glob of CMakeLists.txt.
target_link_libraries(_alkalichi_cpu PRIVATE alkalichi_fftw3)
# FFTW's licence, shipped beside the library it is linked into.
install(FILES "${ALKALICHI_FFTW_HOME}/COPYING" DESTINATION alkalichi RENAME FFTW-COPYING)
