// Stress driver for native/cpu/pool.{h,cpp}, built and run by tests/test_pool.py.
// Usage: pool_stress <case>; exit 0 on success. A deadlock shows up as the caller's timeout. Case
// max_threads prints Pool::max_threads() instead.
#include <atomic>
#include <cfenv>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <sys/resource.h>
#include <sys/wait.h>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <vector>

#include "pool.h"

namespace {

constexpr int SERIAL_ROUNDS = 3000;     // jobs in the serial case
constexpr int CALLER_THREADS = 4;       // Python-like threads calling parallel_for at once
constexpr int CONCURRENT_ROUNDS = 1500; // jobs per caller thread
constexpr int NESTED_ITEMS = 8;         // items of an inner parallel_for
constexpr int NESTED_THREADS = 4;       // threads of an inner parallel_for
constexpr int FORK_ROUNDS = 200;        // jobs in the forked child
constexpr int EXCEPTION_TRIES = 100;    // retries until thread 0 draws an item and throws
constexpr int EXCEPTION_ITEMS = 1000;   // items per exception job
constexpr auto WORKER_DELAY = std::chrono::microseconds(50); // keeps workers busy past the throw
constexpr int FORK_THREADS = 4;                              // threads of a job a body forks from
constexpr int FORK_ITEMS = 8;                                // items of that job
constexpr int DURING_ITEMS = 16; // items of the job another thread forks during
constexpr int DURING_FORKS = 3;  // such forks: a stale worker start shows in 5 of 6 (M3 Max)
constexpr auto FORK_ITEM_TIME = std::chrono::milliseconds(10); // items still running at the fork
constexpr int CHILD_THREADS = 8; // the child's first job: early workers start before it is set
constexpr int CHILD_ITEMS = 64;  // items of that job
constexpr int SLEEPY_ITEMS = 8;  // items of a job whose idle workers fall asleep
constexpr auto SLEEPY_ITEM_TIME = std::chrono::microseconds(300); // > SPIN_TIME (pool.cpp), 20 us
constexpr int ENVIRONMENT_THREADS = 4; // threads of a job run in the caller's environment
constexpr int SKIP_EXIT = 77; // exit status: the case cannot run here (test_pool.py skips it)

// Runs one job; returns the number of violations (item not run exactly once, thread index out of
// range, two items on one thread index at once, inner job miscounted).
int one_job(int n_threads, int n_items, bool nested) {
    std::vector<std::atomic<int>> runs(n_items);
    std::vector<std::atomic<int>> in_use(n_threads);
    std::atomic<int> bad{0};
    parallel_for(n_items, n_threads, 1, [&](int64_t item, int32_t thread) {
        if (thread < 0 || thread >= n_threads) {
            ++bad;
            return;
        }
        bad += in_use[thread].fetch_add(1) != 0;
        ++runs[item];
        if (nested) {
            std::atomic<int> inner{0};
            parallel_for(NESTED_ITEMS, NESTED_THREADS, 1, [&](int64_t, int32_t t) {
                bad += t < 0 || t >= NESTED_THREADS;
                ++inner;
            });
            bad += inner != NESTED_ITEMS;
        }
        --in_use[thread];
    });
    for (auto& r : runs) {
        bad += r != 1;
    }
    return bad;
}

int serial_case(bool nested) {
    int bad = 0;
    for (int r = 0; r < SERIAL_ROUNDS; ++r) {
        bad += one_job(1 + r % 7, 1 + (r * 13) % 50, nested && r % 5 == 0);
    }
    return bad;
}

int concurrent_case() {
    std::atomic<int> bad{0};
    std::vector<std::thread> callers;
    for (int k = 0; k < CALLER_THREADS; ++k) {
        callers.emplace_back([&] {
            for (int r = 0; r < CONCURRENT_ROUNDS; ++r) {
                bad += one_job(2 + r % 6, 2 + (r * 7) % 40, r % 9 == 0);
            }
        });
    }
    for (auto& c : callers) {
        c.join();
    }
    return bad;
}

// Deterministic busy pool: while an outer job holds the pool, another thread runs a full job,
// which must complete on its own threads before the outer job is allowed to finish.
int busy_case() {
    std::atomic<int> bad{0};
    parallel_for(2, 2, 1, [&](int64_t item, int32_t) {
        if (item == 0) {
            std::thread other([&] { bad += one_job(4, 32, false); });
            other.join();
        }
    });
    return bad;
}

// No thread may start: RLIMIT_NPROC = 0 makes pthread_create fail with EAGAIN on Linux, where the
// limit counts threads, except under real user ID 0 or CAP_SYS_RESOURCE
// (https://man7.org/linux/man-pages/man2/setrlimit.2.html). True when a probe thread still starts
// (root, or macOS, which counts processes only).
bool threads_still_start() {
    const rlimit none{0, 0};
    setrlimit(RLIMIT_NPROC, &none);
    try {
        std::thread probe([] {});
        probe.join();
        return true;
    } catch (const std::system_error&) {
        return false;
    }
}

// A busy pool whose fallback threads cannot start: the caller runs every item itself. Returns
// SKIP_EXIT when threads still start under RLIMIT_NPROC = 0.
int busy_spawn_failure_case() {
    std::atomic<int> bad{0};
    std::atomic<bool> skip{false};
    parallel_for(2, 2, 1, [&](int64_t item, int32_t) {
        if (item == 0) {
            if (threads_still_start()) {
                skip = true;
            } else {
                bad += one_job(4, 32, false);
            }
        }
    });
    return skip ? SKIP_EXIT : bad.load();
}

int oversubscribed_case() {
    const int n_threads = 2 * static_cast<int>(std::thread::hardware_concurrency()) + 1;
    return one_job(n_threads, 4 * n_threads, false) + one_job(4, 32, false);
}

// An exception on the caller thread (on_worker false) or on a worker (true) is rethrown on the
// caller, not before every thread is done, and does not terminate.
int exception_case(bool on_worker) {
    for (int attempt = 0; attempt < EXCEPTION_TRIES; ++attempt) {
        std::atomic<int> running{0};
        std::atomic<bool> thrown{false};
        try {
            parallel_for(EXCEPTION_ITEMS, 4, 1, [&](int64_t, int32_t thread) {
                ++running;
                if ((thread != 0) == on_worker && !thrown.exchange(true)) {
                    --running;
                    throw std::runtime_error("drawn thread");
                } else {
                    std::this_thread::sleep_for(WORKER_DELAY);
                    --running;
                }
            });
        } catch (const std::runtime_error&) {
            return (running != 0) + one_job(4, 32, false); // pool reusable after the throw
        }
    }
    std::fprintf(stderr, "the throwing thread never drew an item\n");
    return 1;
}

// A worker exception while the pool is busy: the call's own threads, rethrown on its caller.
int busy_exception_case() {
    std::atomic<int> bad{0};
    parallel_for(2, 2, 1, [&](int64_t item, int32_t) {
        if (item == 0) {
            std::thread other([&] { bad += exception_case(true); });
            other.join();
        }
    });
    return bad;
}

int fork_case() {
    int bad = one_job(4, 20, false); // parent pool exists before the fork
    const pid_t child = fork();
    if (child == 0) {
        int child_bad = 0;
        for (int r = 0; r < FORK_ROUNDS; ++r) {
            child_bad += one_job(4, 20, false);
        }
        _exit(child_bad != 0);
    } else if (child < 0) {
        std::perror("fork");
        return 1;
    } else {
        int status = 0;
        waitpid(child, &status, 0);
        return bad + !(WIFEXITED(status) && WEXITSTATUS(status) == 0) + one_job(4, 20, false);
    }
}

// 0 if the child exited with status 0, else 1.
int wait_child(pid_t child) {
    int status = 0;
    waitpid(child, &status, 0);
    return !(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

// A job whose items outlast the workers' spin, so idle ones sleep; the number of violations.
int sleepy_job() {
    std::vector<std::atomic<int>> runs(SLEEPY_ITEMS);
    parallel_for(SLEEPY_ITEMS, FORK_THREADS, 1, [&](int64_t item, int32_t) {
        ++runs[item];
        std::this_thread::sleep_for(SLEEPY_ITEM_TIME);
    });
    int bad = 0;
    for (auto& r : runs) {
        bad += r != 1;
    }
    return bad;
}

int child_rounds() {
    int bad = 0;
    for (int r = 0; r < FORK_ROUNDS; ++r) {
        bad += one_job(4, 20, false) + sleepy_job();
    }
    return bad;
}

// Child of a fork from a worker's body: runs once that worker's body has returned.
void drive_child() {
    std::this_thread::sleep_for(2 * FORK_ITEM_TIME);
    _exit(child_rounds() != 0);
}

// A pool worker's body forks: in the child that thread ends when the body returns (the child's
// pool does not own it) and a new thread runs jobs on the child's fresh pool.
int fork_worker_body_case() {
    for (int attempt = 0; attempt < EXCEPTION_TRIES; ++attempt) {
        std::atomic<bool> forked{false};
        std::atomic<pid_t> child{0};
        parallel_for(FORK_ITEMS, FORK_THREADS, 1, [&](int64_t, int32_t thread) {
            if (thread != 0 && !forked.exchange(true)) {
                const pid_t pid = fork();
                if (pid == 0) {
                    std::thread(drive_child).detach();
                } else {
                    child = pid; // the parent, or -1
                }
            }
            std::this_thread::sleep_for(FORK_ITEM_TIME);
        });
        if (child > 0) {
            return wait_child(child) + one_job(4, 20, false);
        } else if (child < 0) {
            std::perror("fork");
            return 1;
        }
    }
    std::fprintf(stderr, "no worker drew an item\n");
    return 1;
}

// The caller's body forks: in the child the call throws (the workers' items are in the parent)
// and the pool then runs jobs; in the parent the job completes.
int fork_caller_body_case() {
    std::atomic<bool> forked{false};
    pid_t child = -1; // written by thread 0, which is this thread
    bool threw = false;
    try {
        parallel_for(FORK_ITEMS, FORK_THREADS, 1, [&](int64_t, int32_t thread) {
            if (thread == 0 && !forked.exchange(true)) {
                child = fork();
            }
            std::this_thread::sleep_for(FORK_ITEM_TIME);
        });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (child == 0) {
        _exit(!threw || child_rounds() != 0);
    } else if (child < 0) {
        std::fprintf(stderr, "fork failed or thread 0 drew no item\n");
        return 1;
    } else {
        return threw + wait_child(child) + one_job(4, 20, false);
    }
}

// Another thread forks while a job runs: the child's new workers never run the parent's job.
int fork_during_one_job() {
    std::atomic<int> parent_items{0};
    std::atomic<pid_t> child{0};
    std::thread forker([&] {
        while (parent_items == 0) {
            std::this_thread::yield();
        }
        const pid_t pid = fork();
        if (pid == 0) {
            const int frozen = parent_items;
            const int bad = one_job(CHILD_THREADS, CHILD_ITEMS, false) + child_rounds();
            _exit(bad != 0 || parent_items != frozen);
        } else {
            child = pid; // the parent, or -1
        }
    });
    parallel_for(DURING_ITEMS, FORK_THREADS, 1, [&](int64_t, int32_t) {
        ++parent_items;
        std::this_thread::sleep_for(FORK_ITEM_TIME);
    });
    forker.join();
    if (child < 0) {
        std::perror("fork");
        return 1;
    } else {
        return wait_child(child) + (parent_items != DURING_ITEMS) + one_job(4, 20, false);
    }
}

int fork_during_job_case() {
    int bad = 0;
    for (int f = 0; f < DURING_FORKS; ++f) {
        bad += fork_during_one_job();
    }
    return bad;
}

// Threads of one job that do not run in rounding mode `mode`; each takes exactly one item.
int wrong_rounding(int mode) {
    std::atomic<int> arrived{0};
    std::atomic<int> bad{0};
    parallel_for(ENVIRONMENT_THREADS, ENVIRONMENT_THREADS, 1, [&](int64_t, int32_t) {
        ++arrived;
        while (arrived < ENVIRONMENT_THREADS) {
            std::this_thread::yield();
        }
        bad += std::fegetround() != mode;
    });
    return bad;
}

// The same check on threads spawned because the pool is busy.
int busy_wrong_rounding(int mode) {
    std::atomic<int> bad{0};
    parallel_for(2, 2, 1, [&](int64_t, int32_t) { bad += wrong_rounding(mode); });
    return bad;
}

// Items run in the caller's floating-point environment; its portable part is the rounding mode.
int environment_case() {
    int bad = wrong_rounding(FE_TONEAREST); // the workers start in the default mode
    std::fesetround(FE_UPWARD);
    bad += wrong_rounding(FE_UPWARD) + busy_wrong_rounding(FE_UPWARD);
    std::fesetround(FE_TONEAREST);
    bad += wrong_rounding(FE_TONEAREST);
    return bad;
}

} // namespace

int main(int argc, char** argv) {
    const char* name = argc > 1 ? argv[1] : "";
    int bad = 0;
    if (std::strcmp(name, "serial") == 0) {
        bad = serial_case(false);
    } else if (std::strcmp(name, "nested") == 0) {
        bad = serial_case(true);
    } else if (std::strcmp(name, "concurrent") == 0) {
        bad = concurrent_case();
    } else if (std::strcmp(name, "busy") == 0) {
        bad = busy_case();
    } else if (std::strcmp(name, "oversubscribed") == 0) {
        bad = oversubscribed_case();
    } else if (std::strcmp(name, "exception") == 0) {
        bad = exception_case(false);
    } else if (std::strcmp(name, "worker_exception") == 0) {
        bad = exception_case(true);
    } else if (std::strcmp(name, "busy_exception") == 0) {
        bad = busy_exception_case();
    } else if (std::strcmp(name, "busy_spawn_failure") == 0) {
        bad = busy_spawn_failure_case();
        if (bad == SKIP_EXIT) {
            return SKIP_EXIT;
        }
    } else if (std::strcmp(name, "fork") == 0) {
        bad = fork_case();
    } else if (std::strcmp(name, "fork_worker_body") == 0) {
        bad = fork_worker_body_case();
    } else if (std::strcmp(name, "fork_caller_body") == 0) {
        bad = fork_caller_body_case();
    } else if (std::strcmp(name, "fork_during_job") == 0) {
        bad = fork_during_job_case();
    } else if (std::strcmp(name, "environment") == 0) {
        bad = environment_case();
    } else if (std::strcmp(name, "max_threads") == 0) {
        std::printf("%d\n", Pool::max_threads());
        return 0;
    } else {
        std::fprintf(stderr, "unknown case %s\n", name);
        return 2;
    }
    std::printf("%s bad=%d\n", name, bad);
    return bad != 0;
}
