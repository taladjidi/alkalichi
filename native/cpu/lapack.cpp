#include "lapack.h"
#include "export.h"

namespace {

ak_lapack g_routines{};
bool g_bound = false;

bool complete(const ak_lapack& r) {
    return r.dgeev != nullptr && r.zgetrf != nullptr && r.zgetrs != nullptr &&
           r.zgecon != nullptr && r.dgehrd != nullptr && r.dormhr != nullptr && r.dlahqr != nullptr;
}

} // namespace

extern "C" AK_EXPORT ak_status ak_cpu_set_lapack(const ak_lapack* routines) {
    if (routines == nullptr || !complete(*routines)) {
        return AK_E_LAPACK;
    }
    g_routines = *routines;
    g_bound = true;
    return AK_OK;
}

const ak_lapack* lapack_routines() { return g_bound ? &g_routines : nullptr; }
