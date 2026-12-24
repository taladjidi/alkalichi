#ifndef ALKALICHI_CPU_POOL_H
#define ALKALICHI_CPU_POOL_H

#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cstdint>
#include <exception>
#include <thread>
#include <vector>

// Persistent workers shared by every parallel_for: spawning and joining threads on every call cost
// ~0.1 ms per call, a quarter of a 41-class table. One job at a time; the caller is thread 0. An
// idle worker polls its start word for SPIN_TIME (pool.cpp), then sleeps on it (futex or atomic
// wait).
class Pool {
  public:
    using Body = void (*)(void* job, int32_t thread) noexcept;
    // Runs body(job, t) for t in [0, n_threads) and returns true; false (nothing run) when another
    // job holds the pool (a concurrent or nested call) or n_threads exceeds max_threads(), and the
    // caller spawns its own threads. Only the workers the job uses are woken. Throws
    // std::system_error, with nothing run, if a worker thread cannot be started or the fork handler
    // could not be registered. A fork inside body: in the child, the caller's body returns into a
    // std::runtime_error (the workers' items stay in the parent) and a worker's body returns into
    // the end of its thread.
    static bool try_run(int32_t n_threads, Body body, void* job);
    // Most threads a job runs on the pool, caller included: one per CPU the process may run on when
    // the library loads (its affinity mask on Linux, as os.process_cpu_count; every hardware thread
    // on macOS).
    static int32_t max_threads();
    // Physical cores among those CPUs, at most max_threads(): SMT siblings share a core's FMA
    // units, so a compute-bound job runs one thread per core (sysctl hw.physicalcpu on macOS;
    // distinct (package, core) ids of the affinity mask on Linux; max_threads() if the topology is
    // unread).
    static int32_t physical_cores();
    // Those CPUs less the efficiency cores of Apple silicon (sysctl hw.perflevel1); max_threads()
    // elsewhere.
    static int32_t performance_cores();
};

// Runs f(item, thread_index) for item in [0, n_items). Threads take chunks of `chunk` items from an
// atomic counter. Uses min(n_threads, ceil(n_items / chunk)) threads: the pool's workers, or
// threads spawned and joined for this call if the pool is busy (run_spawned: fewer if some cannot
// start); n_threads <= 1 runs inline. The first exception thrown by f on any thread is rethrown on
// the caller once every thread is done (the other threads finish their items); none escapes a
// thread, which would terminate. In a child forked inside f on the pool, the call throws
// std::runtime_error (Pool::try_run).
template <class F>
void run_chunks(std::atomic<int64_t>& next, int64_t n_items, int64_t chunk, F& f, int32_t thread) {
    for (int64_t c = next++; c * chunk < n_items; c = next++) {
        const int64_t end = std::min(n_items, (c + 1) * chunk);
        for (int64_t i = c * chunk; i < end; ++i) {
            f(i, thread);
        }
    }
}

template <class F> struct ChunkJob {
    std::atomic<int64_t>& next;
    int64_t n_items, chunk;
    F& f;
    std::atomic<bool> failed{false};
    std::exception_ptr error; // the first exception; written by the thread that set failed
    // The caller's rounding mode and flush-to-zero bits, set on every thread that runs items: on
    // Linux a worker starts with those of its creator, and XLA's threads flush subnormals.
    std::fenv_t environment;

    static void run(void* job, int32_t thread) noexcept {
        auto* j = static_cast<ChunkJob*>(job);
        std::fesetenv(&j->environment);
        try {
            run_chunks(j->next, j->n_items, j->chunk, j->f, thread);
        } catch (...) {
            // only the first exception is kept; a later one is dropped
            if (!j->failed.exchange(true)) {
                j->error = std::current_exception();
            }
        }
    }
};

// Runs job on n_spawn threads started for this call (the pool is busy). If a thread cannot start
// (std::system_error, or std::bad_alloc), the caller runs the job as that thread: the threads
// already started and the caller take every item between them.
template <class F> void run_spawned(ChunkJob<F>& job, int32_t n_spawn) {
    std::vector<std::thread> threads;
    try {
        threads.reserve(n_spawn);
        for (int32_t t = 0; t < n_spawn; ++t) {
            threads.emplace_back(&ChunkJob<F>::run, &job, t);
        }
    } catch (...) {
        ChunkJob<F>::run(&job, static_cast<int32_t>(threads.size()));
    }
    for (auto& thread : threads) {
        thread.join();
    }
}

template <class F> void parallel_for(int64_t n_items, int32_t n_threads, int64_t chunk, F&& f) {
    chunk = chunk > 0 ? chunk : 1; // chunk <= 0 means 1
    const int64_t n_chunks = (n_items + chunk - 1) / chunk;
    if (n_threads <= 1 || n_chunks <= 1) {
        for (int64_t i = 0; i < n_items; ++i) {
            f(i, 0);
        }
        return;
    }
    const auto n_spawn = static_cast<int32_t>(std::min<int64_t>(n_threads, n_chunks));
    std::atomic<int64_t> next{0};
    ChunkJob<F> job{next, n_items, chunk, f};
    std::fegetenv(&job.environment);
    if (!Pool::try_run(n_spawn, &ChunkJob<F>::run, &job)) {
        run_spawned(job, n_spawn); // pool busy: this call's own threads
    }
    if (job.failed.load()) {
        std::rethrow_exception(job.error);
    }
}

#endif // ALKALICHI_CPU_POOL_H
