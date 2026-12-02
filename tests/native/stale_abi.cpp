// Stand-in for a library built before ABI 3, built by tests/test_native.py: it reports
// ABI version 2 and lacks the symbols ABI 3 added (ak_cpu_min_rank, ...).
#include <cstdint>

namespace {
constexpr int32_t STALE_ABI_VERSION = 2; // tests/test_native.py STALE_ABI_VERSION
} // namespace

extern "C" int32_t ak_cpu_abi_version() { return STALE_ABI_VERSION; }
