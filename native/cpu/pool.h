#ifndef ALKALICHI_CPU_POOL_H
#define ALKALICHI_CPU_POOL_H

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

// Runs f(item, thread_index) for item in [0, n_items). Threads take chunks of `chunk` items from an
// atomic counter. Spawns min(n_threads, ceil(n_items / chunk)) threads per call and joins them;
// n_threads <= 1 runs inline.
template <class F>
void run_chunks(std::atomic<int64_t>& next, int64_t n_items, int64_t chunk, F& f, int32_t thread) {
    for (int64_t c = next++; c * chunk < n_items; c = next++) {
        const int64_t end = std::min(n_items, (c + 1) * chunk);
        for (int64_t i = c * chunk; i < end; ++i) {
            f(i, thread);
        }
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
