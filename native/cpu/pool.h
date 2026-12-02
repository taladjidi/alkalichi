#ifndef ALKALICHI_CPU_POOL_H
#define ALKALICHI_CPU_POOL_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

// Persistent workers shared by every parallel_for: spawning and joining threads on every call cost
// ~0.1 ms per call, a quarter of a 41-class table. One job at a time; the caller is thread 0.
class Pool {
  public:
    using Body = void (*)(void* job, int32_t thread);
    // Runs body(job, t) for t in [0, n_threads) and returns true; false (nothing run) when another
    // job holds the pool (a concurrent or nested call) or n_threads exceeds the core count, and the
    // caller spawns its own threads. An exception from body on the caller waits for the workers
    // and propagates; one on a worker terminates (as a throwing std::thread did).
    static bool try_run(int32_t n_threads, Body body, void* job);

  private:
    void worker(int32_t thread);
    void run_job(int32_t n_threads, Body body, void* job);
    std::atomic<bool> busy_{false}; // set for the whole job; an atomic, so a nested call is defined
    std::mutex state_;
    std::condition_variable wake_, done_;
    std::vector<std::thread> threads_; // worker t runs thread index t + 1
    uint64_t generation_ = 0;
    int32_t active_ = 0;  // threads of the current job, caller included
    int32_t pending_ = 0; // workers of the current job still running
    Body body_ = nullptr;
    void* job_ = nullptr;
};

// Runs f(item, thread_index) for item in [0, n_items). Threads take chunks of `chunk` items from an
// atomic counter. Uses min(n_threads, ceil(n_items / chunk)) threads: the pool's workers, or
// threads spawned and joined for this call if the pool is busy; n_threads <= 1 runs inline.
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
    static void run(void* job, int32_t thread) {
        auto* j = static_cast<ChunkJob*>(job);
        run_chunks(j->next, j->n_items, j->chunk, j->f, thread);
    }
};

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
    if (Pool::try_run(n_spawn, &ChunkJob<F>::run, &job)) {
        return;
    } else {
        // pool busy: spawn this call's own threads below
    }
    std::vector<std::thread> threads;
    threads.reserve(n_spawn);
    for (int32_t t = 0; t < n_spawn; ++t) {
        threads.emplace_back(run_chunks<F>, std::ref(next), n_items, chunk, std::ref(f), t);
    }
    for (auto& thread : threads) {
        thread.join();
    }
}

#endif // ALKALICHI_CPU_POOL_H
