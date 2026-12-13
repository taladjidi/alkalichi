# VkFFT 1.3.4 (MIT, https://github.com/DTolm/VkFFT/blob/v1.3.4/LICENSE), header only, and the
# metal-cpp its tarball ships (Apache-2.0, metal-cpp/LICENSE.txt), as NLSE's native/metal builds
# them: patched for upstream issue 226 (vkfft_metal_autorelease.patch, NLSE's), and for the plane
# slab's convolution (vkfft_metal_convolution.patch: normalize honoured in the fused inverse, one
# kernel plane shared by the coordinate features). Fetched at
# configure time, once per machine: the tarball is kept in ALKALICHI_VKFFT_DOWNLOAD_DIR and
# fetched again only when its SHA-256 does not match. Without network, set ALKALICHI_VKFFT_URL to
# a local copy, or build without Metal (ALKALICHI_METAL=0).
include(ExternalProject)

if(DEFINED ENV{ALKALICHI_VKFFT_URL})
  set(ALKALICHI_VKFFT_URL_DEFAULT "$ENV{ALKALICHI_VKFFT_URL}")
else()
  set(ALKALICHI_VKFFT_URL_DEFAULT "https://github.com/DTolm/VkFFT/archive/refs/tags/v1.3.4.tar.gz")
endif()
set(ALKALICHI_VKFFT_URL "${ALKALICHI_VKFFT_URL_DEFAULT}" CACHE STRING
    "VkFFT 1.3.4 release tarball: URL or local path")
# SHA-256 of the v1.3.4 tarball, as NLSE's native/metal/vkfft.cmake.
set(ALKALICHI_VKFFT_SHA256 b61055393adb3adc79009fe12401cbfbbdfba584e665e9c35fcbf4b32fb31f30)

# Where the tarball is kept between builds: the environment's ALKALICHI_VKFFT_DOWNLOAD_DIR, else
# the user's cache.
if(DEFINED ENV{ALKALICHI_VKFFT_DOWNLOAD_DIR})
  set(ALKALICHI_VKFFT_DOWNLOAD_DIR_DEFAULT "$ENV{ALKALICHI_VKFFT_DOWNLOAD_DIR}")
else()
  set(ALKALICHI_VKFFT_DOWNLOAD_DIR_DEFAULT "$ENV{HOME}/Library/Caches/alkalichi/vkfft")
endif()
set(ALKALICHI_VKFFT_DOWNLOAD_DIR "${ALKALICHI_VKFFT_DOWNLOAD_DIR_DEFAULT}" CACHE PATH
    "Directory the VkFFT tarball is kept in between builds")

set(ALKALICHI_VKFFT_TARBALL "${ALKALICHI_VKFFT_DOWNLOAD_DIR}/vkfft-1.3.4.tar.gz")
set(ALKALICHI_VKFFT_HELP "Set ALKALICHI_VKFFT_URL to a local copy of the v1.3.4 tarball, or \
ALKALICHI_VKFFT_DOWNLOAD_DIR to a directory holding vkfft-1.3.4.tar.gz, or build without the Metal \
library: ALKALICHI_METAL=0 uv sync (docs/contributing.md).")

# Puts the tarball at TARBALL, unless it is there already, checked against ALKALICHI_VKFFT_SHA256.
function(alkalichi_vkfft_fetch TARBALL)
  if(EXISTS "${TARBALL}")
    file(SHA256 "${TARBALL}" kept)
  else()
    set(kept "")
  endif()
  if(kept STREQUAL ALKALICHI_VKFFT_SHA256)
    # kept from an earlier build
  elseif(EXISTS "${ALKALICHI_VKFFT_URL}")
    get_filename_component(directory "${TARBALL}" DIRECTORY)
    file(MAKE_DIRECTORY "${directory}") # file(DOWNLOAD) makes it, COPY_FILE does not
    file(COPY_FILE "${ALKALICHI_VKFFT_URL}" "${TARBALL}" RESULT copied)
    if(NOT copied EQUAL 0)
      message(FATAL_ERROR "VkFFT: copying ${ALKALICHI_VKFFT_URL} to ${TARBALL} failed: "
              "${copied}. ${ALKALICHI_VKFFT_HELP}")
    else()
      # copied
    endif()
  else()
    file(DOWNLOAD "${ALKALICHI_VKFFT_URL}" "${TARBALL}" STATUS status)
    list(GET status 0 code)
    if(NOT code EQUAL 0)
      file(REMOVE "${TARBALL}")
      message(FATAL_ERROR "VkFFT: downloading ${ALKALICHI_VKFFT_URL} failed: ${status}. "
              "${ALKALICHI_VKFFT_HELP}")
    else()
      # downloaded
    endif()
  endif()
  file(SHA256 "${TARBALL}" found)
  if(NOT found STREQUAL ALKALICHI_VKFFT_SHA256)
    message(FATAL_ERROR
            "VkFFT: ${TARBALL} has SHA-256 ${found}, not ${ALKALICHI_VKFFT_SHA256}")
  else()
    # the release tarball
  endif()
endfunction()

alkalichi_vkfft_fetch("${ALKALICHI_VKFFT_TARBALL}")

set(ALKALICHI_VKFFT_PATCHES ${CMAKE_CURRENT_SOURCE_DIR}/native/metal/vkfft_metal_autorelease.patch
    ${CMAKE_CURRENT_SOURCE_DIR}/native/metal/vkfft_metal_convolution.patch)
# The source directory is named by the patches' digest, as NLSE's: another patch set extracts
# afresh instead of patching a patched tree.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${ALKALICHI_VKFFT_PATCHES})
# patch: -N refuses a hunk already applied, -F 0 one that needs fuzz, -t asks nothing; any
# refusal exits non-zero and fails the build.
set(ALKALICHI_VKFFT_PATCHED "")
set(ALKALICHI_VKFFT_PATCH_COMMAND "")
foreach(patch_file IN LISTS ALKALICHI_VKFFT_PATCHES)
  file(READ ${patch_file} patch_text)
  string(APPEND ALKALICHI_VKFFT_PATCHED "${patch_text}")
  list(APPEND ALKALICHI_VKFFT_PATCH_COMMAND COMMAND patch -p1 -N -F 0 -t -i ${patch_file})
endforeach()
list(REMOVE_AT ALKALICHI_VKFFT_PATCH_COMMAND 0) # the first is PATCH_COMMAND's own
string(SHA256 ALKALICHI_VKFFT_DIGEST "${ALKALICHI_VKFFT_PATCHED}")
string(SUBSTRING ${ALKALICHI_VKFFT_DIGEST} 0 12 ALKALICHI_VKFFT_DIGEST)
set(ALKALICHI_VKFFT_SOURCE ${CMAKE_CURRENT_BINARY_DIR}/vkfft-src-${ALKALICHI_VKFFT_DIGEST})
ExternalProject_Add(alkalichi_vkfft_source
  URL ${ALKALICHI_VKFFT_TARBALL}
  URL_HASH SHA256=${ALKALICHI_VKFFT_SHA256}
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_DIR ${ALKALICHI_VKFFT_SOURCE}
  PATCH_COMMAND ${ALKALICHI_VKFFT_PATCH_COMMAND}
  CONFIGURE_COMMAND ""
  BUILD_COMMAND ""
  INSTALL_COMMAND "")
