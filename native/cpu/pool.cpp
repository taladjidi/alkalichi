// Spin-then-sleep wait ported from NLSE (github.com/taladjidi/NLSE native/cpu/pool.cpp, 9981ca3).
#include "pool.h"

#include <pthread.h>

#include <chrono>
#include <cstddef>
#include <memory>
#include <new>
#include <stdexcept>
#include <system_error>

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <fstream>
#include <set>
#include <string>
#include <utility>
#elif defined(__APPLE__)
#include <sys/sysctl.h>

#include <string_view>
#endif

namespace {

#if defined(__linux__)
// CPUs the loading thread may run on, as os.process_cpu_count (native.N_THREADS): its affinity
// mask (taskset, cgroup cpusets); every hardware thread if the mask does not fit a cpu_set_t (1024
// CPUs).
int32_t usable_cpus() {
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        return CPU_COUNT(&mask);
    } else {
        return static_cast<int32_t>(std::thread::hardware_concurrency());
    }
}

// One topology id of cpu (core_id, physical_package_id), or -1 if it cannot be read.
long topology_id(int cpu, const char* name) {
    std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/" + name);
    long id = -1;
    if (file >> id) {
        return id;
    } else {
        return -1;
    }
}

// Distinct (package, core) of the CPUs in the affinity mask; usable_cpus() if one is unread.
int32_t usable_cores() {
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) {
        return usable_cpus();
    } else {
        std::set<std::pair<long, long>> cores;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &mask)) {
                continue;
            } else {
                const long package = topology_id(cpu, "physical_package_id");
                const long core = topology_id(cpu, "core_id");
                if (package < 0 || core < 0) {
                    return usable_cpus();
                } else {
                    cores.emplace(package, core);
                }
            }
        }
        return static_cast<int32_t>(cores.size());
    }
}

// Every usable CPU: the kinds of cores are not told apart on Linux.
int32_t fast_cores() { return usable_cpus(); }
#else
constexpr std::size_t KIND_NAME = 32; // bytes; "Performance" and "Efficiency" on the M3 Max

// Every hardware thread: macOS has no CPU affinity mask.
int32_t usable_cpus() { return static_cast<int32_t>(std::thread::hardware_concurrency()); }

// The count `name` of sysctl; `unread` if it has none.
int32_t sysctl_count(const char* name, int32_t unread) {
    int count = 0;
    std::size_t size = sizeof(count);
    if (sysctlbyname(name, &count, &size, nullptr, 0) == 0 && count > 0) {
        return count;
    } else {
        return unread;
    }
}

// Apple silicon has no SMT: every hardware thread.
int32_t usable_cores() { return sysctl_count("hw.physicalcpu", usable_cpus()); }

// Apple silicon's second kind of cores where macOS names it "Efficiency"; 0 elsewhere.
int32_t efficiency_cores() {
    char name[KIND_NAME] = {};
    std::size_t size = sizeof(name) - 1;
    if (sysctlbyname("hw.perflevel1.name", name, &size, nullptr, 0) == 0 &&
        std::string_view(name) == "Efficiency") {
        return sysctl_count("hw.perflevel1.physicalcpu", 0);
    } else {
        return 0;
    }
}

int32_t fast_cores() { return usable_cpus() - efficiency_cores(); }
#endif

// Pool workers at most, one per usable CPU; larger requests spawn and join their own threads (no
// idle surplus kept).
const int32_t MAX_THREADS = std::max(1, usable_cpus());

// Pool::physical_cores, read once with MAX_THREADS.
const int32_t PHYSICAL_CORES = std::clamp(usable_cores(), 1, MAX_THREADS);

// Pool::performance_cores, read once with MAX_THREADS.
const int32_t PERFORMANCE_CORES = std::clamp(fast_cores(), 1, MAX_THREADS);

// How long a thread polls a word before it sleeps on it: jobs called back to back skip the wake.
// NLSE native/cpu/pool.cpp:30 (9981ca3), timed: 2000 pauses took 32 us on Zen 2, 0.6 us on M3 Max.
constexpr std::chrono::microseconds SPIN_TIME{20};
// Polls between two clock reads while spinning, count; NLSE native/cpu/pool.cpp:31 (9981ca3).
constexpr int POLLS_PER_CLOCK_READ = 64;
// Bytes between two threads' words, so raising one does not disturb the others' polls: the M3 Max
// line (sysctl hw.cachelinesize = 128); Zen 2 lines are 64.
constexpr std::size_t CACHE_LINE = 128;

// The words threads sleep on: 32 bits, the word a Linux futex waits on.
using Word = std::atomic<std::uint32_t>;
static_assert(sizeof(Word) == sizeof(std::uint32_t) && Word::is_always_lock_free);

// A word one thread waits on; `sleeping` tells the thread that changes it to wake the waiter.
struct alignas(CACHE_LINE) Signal {
    Word word{0};
    std::atomic<bool> sleeping{false};
};

struct State {
    std::atomic<bool> busy{false}; // set for the whole job; an atomic, so a nested call is defined
    std::vector<Signal> start = std::vector<Signal>(static_cast<std::size_t>(MAX_THREADS - 1));
    std::vector<std::thread> workers; // worker t runs thread index t + 1 and waits on start[t]
    Signal done;                      // the current job's workers still running
    Pool::Body body = nullptr;
    void* job = nullptr;
    std::atomic<std::uint32_t> epoch{0}; // raised in a forked child: older jobs are the parent's
};

void pause_once() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#else
#error "the alkalichi pool targets x86-64 and arm64"
#endif
}

// Sleeps while `word` holds `seen`, or returns early: the caller reads again. On Linux a futex:
// gcc 16's std::atomic::wait needs GLIBCXX_3.4.35, newer than the libstdc++ some Pythons load.
void sleep_while(const Word& word, std::uint32_t seen) {
#if defined(__linux__)
    syscall(SYS_futex, &word, FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
#else
    word.wait(seen, std::memory_order_acquire);
#endif
}

void wake_one(Word& word) {
#if defined(__linux__)
    syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#else
    word.notify_one();
#endif
}

// Polls `word` for SPIN_TIME at most; returns its last value (`seen` if it did not change).
std::uint32_t spin_while(const Word& word, std::uint32_t seen) {
    const auto deadline = std::chrono::steady_clock::now() + SPIN_TIME;
    for (int poll = 1;; ++poll) {
        const std::uint32_t now = word.load(std::memory_order_acquire);
        if (now != seen) {
            return now;
        } else if (poll % POLLS_PER_CLOCK_READ == 0 &&
                   std::chrono::steady_clock::now() >= deadline) {
            return now;
        } else {
            pause_once();
        }
    }
}

// Sleeps until `signal.word` differs from `seen` and returns it. `sleeping` is stored before the
// word is read, and wake_if_sleeping reads it after the word changes (both sequentially
// consistent): either this thread sees the change or the other sees it asleep.
std::uint32_t sleep_until_change(Signal& signal, std::uint32_t seen) {
    for (;;) {
        signal.sleeping.store(true);
        const std::uint32_t now = signal.word.load();
        if (now != seen) {
            signal.sleeping.store(false, std::memory_order_relaxed);
            return now;
        } else {
            sleep_while(signal.word, seen);
        }
    }
}

// Returns the first value of `signal.word` other than `seen`: polls, then sleeps.
std::uint32_t wait_change(Signal& signal, std::uint32_t seen) {
    const std::uint32_t now = spin_while(signal.word, seen);
    return now != seen ? now : sleep_until_change(signal, seen);
}

// Call after a sequentially consistent change of `signal.word`.
void wake_if_sleeping(Signal& signal) {
    // else: the waiter polls the word, or reads it before it sleeps
    if (signal.sleeping.load()) {
        wake_one(signal.word);
    }
}

void raise(Signal& signal) {
    signal.word.fetch_add(1);
    wake_if_sleeping(signal);
}

void finish_job(State& shared) {
    if (shared.done.word.fetch_sub(1) == 1) {
        wake_if_sleeping(shared.done);
    }
}

// Runs the jobs raised on start[thread - 1]. In a child forked by its body, this thread is not one
// of the pool's (epoch raised): it leaves, ending the thread, and touches no pool state; if it was
// the child's last thread, the child exits with status 0, as if by exit(0) (POSIX pthread_exit).
void worker_loop(State* shared, int32_t thread, std::uint32_t seen, std::uint32_t epoch) {
    Signal& start = shared->start[static_cast<std::size_t>(thread - 1)];
    for (;;) {
        seen = wait_change(start, seen);
        shared->body(shared->job, thread);
        if (shared->epoch.load(std::memory_order_relaxed) != epoch) {
            return;
        } else {
            finish_job(*shared); // the job lives on the caller's stack: nothing reads it after this
        }
    }
}

// Starts workers until the pool has n_workers; throws (std::system_error) if one cannot start.
// A new worker waits for the next raise of its word, never for one made before it existed.
void grow_workers(State& shared, int32_t n_workers) {
    while (static_cast<int32_t>(shared.workers.size()) < n_workers) {
        const auto thread = static_cast<int32_t>(shared.workers.size()) + 1;
        Signal& start = shared.start[static_cast<std::size_t>(thread - 1)];
        start.sleeping.store(false, std::memory_order_relaxed); // a forked child's may be stale
        shared.workers.emplace_back(worker_loop, &shared, thread,
                                    start.word.load(std::memory_order_relaxed),
                                    shared.epoch.load(std::memory_order_relaxed));
    }
}

// Runs body on the caller and the first n_threads - 1 workers, which exist; the others sleep on.
// Throws std::runtime_error in a child forked by the caller's body: the workers' items are lost.
void run_job(State& shared, int32_t n_threads, Pool::Body body, void* job) {
    const auto n_workers = static_cast<std::uint32_t>(n_threads - 1);
    const std::uint32_t epoch = shared.epoch.load(std::memory_order_relaxed);
    shared.body = body;
    shared.job = job;
    shared.done.word.store(n_workers, std::memory_order_relaxed);
    for (std::size_t t = 0; t < n_workers; ++t) {
        raise(shared.start[t]);
    }
    body(job, 0);
    if (shared.epoch.load(std::memory_order_relaxed) != epoch) {
        throw std::runtime_error("parallel_for: forked inside a job; the child lacks its workers");
    } else {
        for (std::uint32_t left = n_workers; left != 0;) {
            left = wait_change(shared.done, left);
        }
    }
}

// The process's pool, built at first use; never deleted (a joinable std::thread destroyed at exit
// terminates). An atomic, not a function-local static, so a fork during the build leaves no guard
// held in the child. The library must never be dlclose'd: the workers' code and the fork handler
// would be unmapped (ctypes and XLA never unload it).
std::atomic<State*> shared_state{nullptr};

// A forked child has the parent's state but none of its workers: the parent's std::thread objects
// are leaked (never joined), the pool restarts empty and the epoch tells the threads of an
// interrupted job (worker_loop, run_job). Allocates nothing.
void forget_workers() {
    State* shared = shared_state.load(std::memory_order_relaxed);
    if (shared != nullptr) {
        new (&shared->workers) std::vector<std::thread>;
        shared->done.word.store(0, std::memory_order_relaxed);
        shared->busy.store(false, std::memory_order_relaxed);
        shared->epoch.fetch_add(1, std::memory_order_relaxed);
    }
}

// Registered when the library loads, before any pool exists; pthread_atfork's error number or 0.
const int FORK_HANDLER_ERROR = pthread_atfork(nullptr, nullptr, forget_workers);

State& installed_state() {
    State* shared = shared_state.load(std::memory_order_acquire);
    if (shared != nullptr) {
        return *shared;
    } else {
        auto fresh = std::make_unique<State>();
        if (shared_state.compare_exchange_strong(shared, fresh.get(), std::memory_order_acq_rel,
                                                 std::memory_order_acquire)) {
            return *fresh.release();
        } else {
            return *shared; // another thread installed its pool first; ours is freed
        }
    }
}

// Throws std::system_error if the fork handler could not be registered.
State& state() {
    if (FORK_HANDLER_ERROR != 0) {
        throw std::system_error(FORK_HANDLER_ERROR, std::generic_category(), "pthread_atfork");
    } else {
        return installed_state();
    }
}

} // namespace

bool Pool::try_run(int32_t n_threads, Body body, void* job) {
    State& shared = state();
    if (n_threads > MAX_THREADS || shared.busy.exchange(true, std::memory_order_acquire)) {
        return false;
    } else {
        try {
            grow_workers(shared, n_threads - 1);
        } catch (...) { // a worker thread failed to start: nothing ran
            shared.busy.store(false, std::memory_order_release);
            throw;
        }
        run_job(shared, n_threads, body, job);
        shared.busy.store(false, std::memory_order_release);
        return true;
    }
}

int32_t Pool::max_threads() { return MAX_THREADS; }

int32_t Pool::physical_cores() { return PHYSICAL_CORES; }

int32_t Pool::performance_cores() { return PERFORMANCE_CORES; }
