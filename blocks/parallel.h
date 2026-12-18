// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Terms: docs/glossary.md.

// Lightweight std::thread pool for independent verifier work in blocks/.
// Controlled by set_verify_threads() (wired from cp_verify's -j <threads>) or, when not set
// explicitly, by the BLK_VERIFY_THREADS environment variable. Defaults to 1 thread for 100%
// backward compatibility. Worker threads run with thread count 1 to avoid nested oversubscription.
// Callers must never mutate shared Fiat-Shamir transcript or TreeValues state inside parallel
// callbacks: collect per-item outputs in pre-allocated arrays and reduce deterministically.
#pragma once
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#include "base.h"

namespace blk {

namespace detail {

inline unsigned clamp_verify_threads(unsigned n) {
  if (n < 1) return 1;
  if (n > 256) return 256;
  return n;
}

inline unsigned parse_verify_threads_env() {
  const char *env = std::getenv("BLK_VERIFY_THREADS");
  if (!env || !*env) return 1;
  char *end = nullptr;
  const unsigned long v = std::strtoul(env, &end, 10);
  if (end == env || *end != '\0' || v < 1) return 1;
  return clamp_verify_threads(v > 256 ? 256u : static_cast<unsigned>(v));
}

inline std::atomic<bool> &verify_threads_explicit() {
  static std::atomic<bool> flag{false};
  return flag;
}

inline unsigned &verify_threads_slot() {
  // 0 means unset on this thread.
  static thread_local unsigned n = 0;
  return n;
}

// Fork-safe persistent worker pool. Lazily spawns up to (nt - 1) worker threads on first use
// and reuses them across parallel_for calls to avoid per-call OS thread creation overhead.
class VerifyPool {
 public:
  VerifyPool() = default;
  VerifyPool(const VerifyPool &) = delete;
  VerifyPool &operator=(const VerifyPool &) = delete;

  ~VerifyPool() {
    for (auto &s : slots_) {
      {
        std::lock_guard<std::mutex> lk(s->mu);
        s->stop = true;
      }
      s->cv.notify_one();
    }
    for (std::thread &t : workers_)
      if (t.joinable()) t.join();
  }

  // Runs fn(ctx) on the calling thread and up to (nt - 1) pool workers.
  // If the pool is already busy (e.g., concurrent callers), runs fn(ctx) sequentially on the caller.
  void dispatch(unsigned nt, void (*fn)(void *), void *ctx) {
    std::unique_lock<std::mutex> run_lk(run_mu_, std::try_to_lock);
    if (!run_lk.owns_lock() || nt <= 1) {
      fn(ctx);
      return;
    }
    const unsigned want_workers = nt - 1;
    if (workers_.size() < want_workers) {
      try {
        while (workers_.size() < want_workers) {
          slots_.emplace_back(std::make_unique<Slot>());
          Slot *slot = slots_.back().get();
          workers_.emplace_back([this, slot]() { worker_loop(slot); });
        }
      } catch (const std::system_error &) {
        if (slots_.size() > workers_.size()) slots_.pop_back();
      } catch (const std::bad_alloc &) {
        if (slots_.size() > workers_.size()) slots_.pop_back();
      }
    }
    const unsigned use_workers = static_cast<unsigned>(std::min<size_t>(want_workers, workers_.size()));
    if (use_workers == 0) {
      fn(ctx);
      return;
    }
    task_fn_ = fn;
    task_ctx_ = ctx;
    active_workers_ = use_workers;
    done_workers_.store(0, std::memory_order_release);
    for (unsigned i = 0; i < use_workers; ++i) {
      Slot &s = *slots_[i];
      {
        std::lock_guard<std::mutex> lk(s.mu);
        ++s.epoch;
      }
      s.cv.notify_one();
    }
    fn(ctx);
    if (done_workers_.load(std::memory_order_acquire) != use_workers) {
      std::unique_lock<std::mutex> lk(done_mu_);
      cv_done_.wait(lk, [&]() { return done_workers_.load(std::memory_order_acquire) == use_workers; });
    }
  }

 private:
  struct alignas(64) Slot {
    std::mutex mu;
    std::condition_variable cv;
    u64 epoch = 0;
    bool stop = false;
  };

  void worker_loop(Slot *slot) {
    verify_threads_slot() = 1;
    u64 seen_epoch = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(slot->mu);
        slot->cv.wait(lk, [&]() { return slot->stop || slot->epoch != seen_epoch; });
        if (slot->stop) return;
        seen_epoch = slot->epoch;
      }
      void (*fn)(void *) = task_fn_;
      void *ctx = task_ctx_;
      fn(ctx);
      if (done_workers_.fetch_add(1, std::memory_order_acq_rel) + 1 == active_workers_) {
        std::lock_guard<std::mutex> lk(done_mu_);
        cv_done_.notify_one();
      }
    }
  }

  std::mutex run_mu_;
  std::mutex done_mu_;
  std::condition_variable cv_done_;
  std::vector<std::unique_ptr<Slot>> slots_;
  std::vector<std::thread> workers_;
  void (*task_fn_)(void *) = nullptr;
  void *task_ctx_ = nullptr;
  unsigned active_workers_ = 0;
  std::atomic<unsigned> done_workers_{0};
};

inline VerifyPool &verify_pool() {
#if defined(__unix__) || defined(__APPLE__)
  struct Holder {
    pid_t pid = ::getpid();
    VerifyPool *pool = new VerifyPool();
    ~Holder() {
      if (pid == ::getpid()) delete pool;
    }
  };
  static Holder holder;
  const pid_t now = ::getpid();
  if (holder.pid != now) {
    // After fork(), the parent's threads do not exist in the child: create a fresh pool.
    holder.pid = now;
    holder.pool = new VerifyPool();
  }
  return *holder.pool;
#else
  static VerifyPool pool;
  return pool;
#endif
}

}  // namespace detail

// Sets the thread count for parallel verifier loops on the current thread (clamped to [1, 256]).
inline void set_verify_threads(unsigned n) {
  detail::verify_threads_explicit().store(true, std::memory_order_relaxed);
  detail::verify_threads_slot() = detail::clamp_verify_threads(n);
}

// Returns the active thread count for parallel verifier loops on the current thread (default 1).
inline unsigned verify_threads() {
  unsigned &slot = detail::verify_threads_slot();
  if (slot == 0) {
    slot = detail::verify_threads_explicit().load(std::memory_order_relaxed) ? 1u : detail::parse_verify_threads_env();
  }
  return slot;
}

// Runs fn(lo, hi) across disjoint contiguous sub-ranges covering [0, n) using up to `threads`
// (or verify_threads() when threads == 0) std::threads. Falls back to sequential execution when
// the effective thread count is 1 or n <= min_per_thread.
template <class Fn>
inline void parallel_for_range(size_t n, size_t min_per_thread, Fn &&fn, unsigned threads = 0) {
  if (n == 0) return;
  const unsigned requested = threads ? detail::clamp_verify_threads(threads) : verify_threads();
  const size_t min_chunk = min_per_thread < 1 ? 1 : min_per_thread;
  if (requested <= 1 || n <= min_chunk) {
    fn(size_t(0), n);
    return;
  }
  const size_t max_workers = (n + min_chunk - 1) / min_chunk;
  const unsigned nt = static_cast<unsigned>(std::min<size_t>(requested, max_workers));
  if (nt <= 1) {
    fn(size_t(0), n);
    return;
  }
  const size_t num_chunks = std::min<size_t>(max_workers, static_cast<size_t>(nt) * 4);
  struct Ctx {
    size_t n;
    size_t num_chunks;
    std::atomic<size_t> next_chunk{0};
    Fn *fn;
  } ctx{n, num_chunks, {0}, &fn};
  auto runner = [](void *raw) {
    Ctx *c = static_cast<Ctx *>(raw);
    for (;;) {
      const size_t chunk = c->next_chunk.fetch_add(1, std::memory_order_relaxed);
      if (chunk >= c->num_chunks) break;
      const size_t lo = (chunk * c->n) / c->num_chunks;
      const size_t hi = ((chunk + 1) * c->n) / c->num_chunks;
      if (lo < hi) (*c->fn)(lo, hi);
    }
  };
  unsigned &slot = detail::verify_threads_slot();
  const unsigned prev = slot;
  slot = 1;
  detail::verify_pool().dispatch(nt, runner, &ctx);
  slot = prev;
}

// Runs fn(i) for all i in [0, n) in parallel.
template <class Fn>
inline void parallel_for(size_t n, size_t min_per_thread, Fn &&fn, unsigned threads = 0) {
  parallel_for_range(
      n, min_per_thread,
      [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i++) fn(i);
      },
      threads);
}

}  // namespace blk
