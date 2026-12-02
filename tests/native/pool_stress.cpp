// Stress driver for native/cpu/pool.{h,cpp}, built and run by tests/test_pool.py.
// Usage: pool_stress <case>; exit 0 on success. A deadlock shows up as the caller's timeout.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <sys/wait.h>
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
        } else {
            // valid index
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
        } else {
            // flat job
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
        } else {
            // the other item keeps a worker in the job
        }
    });
    return bad;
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
        } else {
            // the other item keeps a worker in the job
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
    } else if (std::strcmp(name, "fork") == 0) {
        bad = fork_case();
    } else {
        std::fprintf(stderr, "unknown case %s\n", name);
        return 2;
    }
    std::printf("%s bad=%d\n", name, bad);
    return bad != 0;
}
