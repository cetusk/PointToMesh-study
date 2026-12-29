// Copyright 2026 PointToMesh-study contributors
// Licensed under the Apache License, Version 2.0
// Phase 36: Zero-Dependency Deterministic C++20 parallel_for (std::thread work-stealing)
//   - Works on EVERY C++20 compiler (Zig, Clang, MSVC, GCC) even without OpenMP/libomp!
//   - Automatically compiles to pure inline sequential loop under WebAssembly (__EMSCRIPTEN__),
//     preserving zero COOP/COEP browser compatibility.
//   - Guarded against nested thread oversubscription via thread_local flag.
//   - Bitwise-identical to single-threaded execution whenever fn(i) writes only to index i.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#ifndef __EMSCRIPTEN__
#include <thread>
#include <vector>
#endif

namespace p2m {

template <typename Fn>
inline void parallel_for_range(size_t n, size_t min_parallel_n, size_t chunk_size, Fn&& fn) {
    if (n == 0) return;
#if defined(__EMSCRIPTEN__)
    (void)min_parallel_n;
    (void)chunk_size;
    fn(size_t{0}, n);
#else
    static thread_local bool in_parallel = false;
    const unsigned int hw = std::thread::hardware_concurrency();
    if (in_parallel || n < min_parallel_n || hw <= 1) {
        fn(size_t{0}, n);
        return;
    }
    const size_t step = std::max<size_t>(1, chunk_size);
    const size_t max_chunks = (n + step - 1) / step;
    const size_t n_threads = std::min<size_t>(static_cast<size_t>(hw), max_chunks);
    if (n_threads <= 1) {
        fn(size_t{0}, n);
        return;
    }

    std::atomic<size_t> next_idx{0};
    auto worker = [&]() {
        in_parallel = true;
        while (true) {
            const size_t start = next_idx.fetch_add(step, std::memory_order_relaxed);
            if (start >= n) break;
            const size_t end = std::min(n, start + step);
            fn(start, end);
        }
        in_parallel = false;
    };

    std::vector<std::thread> pool;
    pool.reserve(n_threads - 1);
    for (size_t t = 1; t < n_threads; ++t) {
        pool.emplace_back(worker);
    }
    worker();  // Calling thread participates directly (zero idle overhead!)
    for (auto& th : pool) th.join();
#endif
}

}  // namespace p2m
