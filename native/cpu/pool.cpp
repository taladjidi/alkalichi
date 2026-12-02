#include "pool.h"

#include <exception>

#include <unistd.h>

namespace {

// Pool workers at most; larger requests spawn and join their own threads (no idle surplus kept).
const int32_t MAX_THREADS = static_cast<int32_t>(std::max(1u, std::thread::hardware_concurrency()));

// An exception escaping a worker terminates, as it did from a spawned std::thread.
void run_noexcept(Pool::Body body, void* job, int32_t thread) noexcept { body(job, thread); }

// A forked child has the parent's pool object but none of its threads: it builds its own pool and
// leaks the parent's copy (destroying it would join threads that do not exist). shortcut: a fork
// while another thread holds `guard` deadlocks the child (window of a few instructions); add
// pthread_atfork if forking callers appear. The library must never be dlclose'd: the workers'
// code would be unmapped (ctypes and XLA never unload it).
Pool* process_pool() {
    static std::mutex guard;
    static Pool* pool = nullptr;
    static pid_t pool_owner = 0;
    std::lock_guard lock(guard);
    const pid_t self = getpid();
    if (pool == nullptr || pool_owner != self) {
        pool = new Pool(); // never deleted: workers block in wait until the process exits
        pool_owner = self;
    } else {
        // pool already built in this process
    }
    return pool;
}

} // namespace

bool Pool::try_run(int32_t n_threads, Body body, void* job) {
    Pool& pool = *process_pool();
    if (n_threads > MAX_THREADS || pool.busy_.exchange(true, std::memory_order_acquire)) {
        return false;
    } else {
        try {
            pool.run_job(n_threads, body, job);
        } catch (...) {
            pool.busy_.store(false, std::memory_order_release);
            throw;
        }
        pool.busy_.store(false, std::memory_order_release);
        return true;
    }
}

void Pool::run_job(int32_t n_threads, Body body, void* job) {
    std::unique_lock lock(state_);
    while (static_cast<int32_t>(threads_.size()) < n_threads - 1) {
        const auto index = static_cast<int32_t>(threads_.size());
        threads_.emplace_back(&Pool::worker, this, index + 1);
    }
    body_ = body;
    job_ = job;
    active_ = n_threads;
    pending_ = n_threads - 1;
    ++generation_;
    lock.unlock();
    wake_.notify_all();
    std::exception_ptr error;
    try {
        body(job, 0);
    } catch (...) {
        error = std::current_exception(); // workers still read job: wait for them first
    }
    lock.lock();
    done_.wait(lock, [&] { return pending_ == 0; });
    if (error) {
        std::rethrow_exception(error);
    } else {
        // job done on every thread
    }
}

void Pool::worker(int32_t thread) {
    uint64_t seen = 0;
    std::unique_lock lock(state_);
    for (;;) {
        wake_.wait(lock, [&] { return generation_ != seen; });
        seen = generation_;
        if (thread < active_) {
            const Body body = body_;
            void* job = job_;
            lock.unlock();
            run_noexcept(body, job, thread);
            lock.lock();
            if (--pending_ == 0) {
                done_.notify_one();
            } else {
                // other workers of this job still running
            }
        } else {
            // not part of this job (it uses fewer threads): wait for the next generation
        }
    }
}
