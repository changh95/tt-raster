// SPDX-License-Identifier: Apache-2.0

#include "ttraster/parallel.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ttr {

namespace {

inline void cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#else
    std::this_thread::yield();
#endif
}

struct Job {
    const std::function<void(size_t)>* fn = nullptr;
    size_t n = 0;
    size_t chunk = 1;
    size_t helpers_wanted = 0;   // workers that may join besides the caller
    size_t helpers_joined = 0;   // guarded by the pool mutex
    alignas(64) std::atomic<size_t> next{0};
    alignas(64) std::atomic<size_t> finished{0};
    std::mutex error_mutex;
    std::exception_ptr error;
    std::mutex done_mutex;
    std::condition_variable done_cv;

    // Claim items in small chunks until none are left, then credit `finished` once.
    void work() {
        size_t local_done = 0;
        for (;;) {
            const size_t lo = next.fetch_add(chunk, std::memory_order_relaxed);
            if (lo >= n) break;
            const size_t hi = std::min(n, lo + chunk);
            for (size_t i = lo; i < hi; i++) {
                try {
                    (*fn)(i);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error) error = std::current_exception();
                }
            }
            local_done += hi - lo;
        }
        if (local_done > 0) {
            if (finished.fetch_add(local_done, std::memory_order_release) + local_done == n) {
                std::lock_guard<std::mutex> lock(done_mutex);
                done_cv.notify_all();
            }
        }
    }
};

class Pool {
public:
    Pool() {
        const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
        for (size_t t = 0; t + 1 < hw; t++) {   // the caller of parallel_for is the last thread
            workers_.emplace_back([this] { loop(); });
        }
    }
    ~Pool() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stop_.store(true, std::memory_order_relaxed);
            job_gen_.fetch_add(1, std::memory_order_release);
        }
        cv_.notify_all();
        for (auto& w : workers_) w.join();
    }
    size_t size() const { return workers_.size() + 1; }

    void run(size_t n, size_t max_threads, const std::function<void(size_t)>& fn) {
        const size_t threads = std::min(max_threads != 0 ? max_threads : size(), size());
        if (n == 0) return;
        if (n == 1 || threads <= 1) {
            for (size_t i = 0; i < n; i++) fn(i);
            return;
        }
        auto job = std::make_shared<Job>();
        job->fn = &fn;
        job->n = n;
        job->chunk = (n >= threads * 8) ? std::min<size_t>(8, n / (threads * 8)) : 1;
        job->helpers_wanted = std::min(threads, n) - 1;
        size_t need_wake = 0;
        {
            std::lock_guard<std::mutex> lock(m_);
            jobs_.push_back(job);
            job_gen_.fetch_add(1, std::memory_order_release);
            need_wake = sleepers_;
        }
        if (need_wake > 0) {
            if (job->helpers_wanted == 1) cv_.notify_one(); else cv_.notify_all();
        }
        job->work();   // the caller helps
        if (job->finished.load(std::memory_order_acquire) != n) {
            for (int spin = 0; spin < 4096 && job->finished.load(std::memory_order_acquire) != n; spin++) {
                cpu_pause();
            }
            if (job->finished.load(std::memory_order_acquire) != n) {
                std::unique_lock<std::mutex> lock(job->done_mutex);
                job->done_cv.wait(lock, [&] { return job->finished.load(std::memory_order_acquire) == n; });
            }
        }
        {
            std::lock_guard<std::mutex> lock(m_);   // drop the job if no worker has seen it exhausted yet
            auto it = std::find(jobs_.begin(), jobs_.end(), job);
            if (it != jobs_.end()) jobs_.erase(it);
        }
        if (job->error) std::rethrow_exception(job->error);
    }

private:
    void loop() {
        for (;;) {
            std::shared_ptr<Job> job;
            uint64_t seen_gen = 0;
            {
                std::unique_lock<std::mutex> lock(m_);
                if (stop_.load(std::memory_order_relaxed)) return;
                for (auto& j : jobs_) {
                    if (j->helpers_joined < j->helpers_wanted && j->next.load(std::memory_order_relaxed) < j->n) {
                        j->helpers_joined++;
                        job = j;
                        break;
                    }
                }
                if (!job) seen_gen = job_gen_.load(std::memory_order_relaxed);
            }
            if (job) {
                job->work();
                continue;
            }
            // Brief spin so consecutive host stages of a frame avoid kernel futex sleep/wake latency,
            // without burning CPU on shared hosts during long device waits or idle periods.
            bool woke_early = false;
            for (int s = 0; s < 512; s++) {
                if (job_gen_.load(std::memory_order_acquire) != seen_gen ||
                    stop_.load(std::memory_order_relaxed)) {
                    woke_early = true;
                    break;
                }
                cpu_pause();
            }
            if (woke_early) continue;

            std::unique_lock<std::mutex> lock(m_);
            if (stop_.load(std::memory_order_relaxed)) return;
            if (job_gen_.load(std::memory_order_relaxed) != seen_gen) continue;
            sleepers_++;
            cv_.wait(lock, [&] {
                return stop_.load(std::memory_order_relaxed) ||
                       job_gen_.load(std::memory_order_relaxed) != seen_gen;
            });
            sleepers_--;
        }
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> jobs_;
    std::vector<std::thread> workers_;
    size_t sleepers_ = 0;
    alignas(64) std::atomic<uint64_t> job_gen_{0};
    std::atomic<bool> stop_{false};
};

Pool& pool() {
    static Pool p;
    return p;
}

}  // namespace

void parallel_for(size_t n, size_t max_threads, const std::function<void(size_t)>& fn) { pool().run(n, max_threads, fn); }

}  // namespace ttr
