# proxima

**A bandwidth-first HNSW: approximate nearest-neighbor search from scratch in modern C++17 — integer-domain graph traversal with exact float re-ranking, and cache-aware graph layout.**

Most ANN libraries treat HNSW search as a compute problem. At realistic scale it isn't — it's a
**memory bandwidth** problem. Every hop in the graph drags an entire float32 vector (512 bytes at
d=128) through the cache hierarchy to compute one distance, and the access pattern is a random
walk. proxima is an HNSW implementation built around that observation, and it attacks
bytes-per-hop on two independent axes:

1. **SQ8 fast lane — traverse in int8, answer in float32.** The graph walk runs entirely on
   int8-quantized vectors using AVX2 integer kernels (`vpmaddwd` multiply-accumulate — no
   int→float conversion anywhere in the hot loop), cutting traversal bandwidth **4×**. The
   candidate pool is then re-ranked with exact float32 distances, so **returned distances are
   exact** and recall stays at float level. FAISS's `IndexHNSWSQ` also stores int8 codes — but it
   decodes them back to float for every distance and returns quantized rankings, which caps its
   recall permanently (see the benchmark: it plateaus while proxima-sq8 keeps climbing to 1.0).
2. **Cache-aware relabeling (`index.reorder()`).** After build, nodes are renumbered in BFS order
   from the entry point, so vectors that are traversed together sit together in memory. It's a
   pure permutation — results are bit-identical — queries just miss cache less.

The rest of the implementation is the full Malkov & Yashunin
[paper](https://arxiv.org/abs/1603.09320) (TPAMI 2018), implemented — not wrapped — and
benchmarked honestly against [hnswlib](https://github.com/nmslib/hnswlib) and
[FAISS](https://github.com/facebookresearch/faiss) on the same data, same parameters,
single-threaded.

> **New to vector search?** [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md) explains everything
> from zero — what embeddings are, how HNSW works, what proxima adds, and how to read the
> benchmark — with diagrams.

```python
import numpy as np, proxima

index = proxima.Index(dim=128, space="l2", M=16, ef_construction=200)
index.add(np.random.rand(100_000, 128).astype(np.float32))
index.reorder()                                  # cache-aware layout, results unchanged

labels, distances = index.search(queries, k=10, ef=80, mode="sq8")
# int8 traversal + exact float32 re-rank: distances are exact

index.save("vectors.idx"); index = proxima.load("vectors.idx")
```

## Benchmarks

<!-- BENCH:START -->
**Setup:** 100,000 × 128d float32 (clustered Gaussian mixture), 1,000 held-out in-distribution
queries, exact brute-force ground truth, k=10, M=16, efConstruction=200. Build **and** search
single-threaded for all libraries. Intel Core Ultra 9 185H, MSVC 19.42 `/O2 /arch:AVX2`,
Windows 11. Reproduce with `python bench/bench.py`.

![recall@10 vs QPS](bench/results/recall_qps.png)

| index | build (s) | ef=20 | ef=80 | ef=160 | ef=640 | recall ceiling |
|---|---|---|---|---|---|---|
| **proxima-sq8** (reorder + int8 traversal + exact re-rank) | **11.5** | 0.834 / **40,402** | 0.993 / **18,090** | 0.999 / **12,049** | 1.000 / **5,621** | **0.9996** |
| proxima (float32) | 11.5 | 0.850 / 24,966 | 0.993 / 10,343 | 0.999 / 7,221 | 1.000 / 3,475 | 0.9996 |
| hnswlib | 13.9 | 0.849 / 20,265 | 0.991 / 8,741 | 0.998 / 6,684 | 1.000 / 3,663 | 0.9996 |
| FAISS HNSWFlat | 16.7 | 0.856 / 19,185 | 0.992 / 7,444 | 0.999 / 4,823 | 1.000 / 1,633 | 0.9996 |
| FAISS HNSWSQ (int8, no re-rank) | 36.1 | 0.796 / 9,383 | 0.899 / 4,381 | 0.902 / 3,156 | 0.902 / 1,335 | **0.9017** |

cell = recall@10 / queries-per-second · full sweep in [bench/results/results.md](bench/results/results.md)

**What the numbers say:**

- **At every recall target above 0.95, the SQ8 fast lane is the fastest index on the board** —
  1.67× proxima's own float path, 1.8× hnswlib, and 2.5× FAISS HNSWFlat at ≈0.999 recall.
  The gap is the bandwidth thesis made visible: at 100K×128d the float vectors (51 MB) spill the
  24 MB L3, the int8 codes (12.8 MB) mostly don't.
- **The re-rank is what separates "quantized index" from "quantized traversal."** FAISS HNSWSQ
  uses the same 8 bits per dimension but ranks by decoded distances: its recall flatlines at
  0.9017 and no ef budget recovers it. proxima-sq8 walks on the same-sized codes but answers in
  float32 — same 0.9996 ceiling as the float indexes, with exact returned distances.
- **Where float still wins (honesty corner):** below ~0.9 recall (ef≈10) the sq8 pool is too small
  for the re-rank to repair quantization noise — take the float path there. These are also numbers
  from one synthetic distribution on one machine; SIFT1M/GIST runs are the next step, and at 1M+
  vectors the bandwidth gap should widen, not shrink.
<!-- BENCH:END -->

## What's implemented

- **The full HNSW algorithm** — probabilistic layer assignment (`level ~ floor(-ln(U) · 1/ln(M))`),
  greedy descent through upper layers, beam search (Algorithm 2) with the candidate/result
  two-heap scheme, and the **diversity-preserving neighbor-selection heuristic** (Algorithm 4),
  including back-link shrinking when a node's neighborhood overflows.
- **One traversal, two engines** — the beam search is templated on a distance functor, so the
  float32 path and the int8 path share one verified implementation. The int8 kernels widen to
  int16 and multiply-accumulate with `vpmaddwd`, two independent accumulators to hide latency.
- **A single global quantization scale** — codes share one symmetric scale, so raw integer
  distances order identically to the quantized metric: traversal needs no per-dimension
  rescaling, and the kernel stays branch-free integer math end to end.
- **AVX2 + FMA float kernels** — two 8-lane accumulators, scalar fallback selected at compile time.
  L2, inner product, and cosine spaces.
- **Cache-conscious layout** — layer-0 adjacency lives in one flat `uint32` array
  (`[count, n0, n1, ...]` cells, fixed stride). Upper layers are sparse (~1/M of nodes per level)
  and live in per-node blocks. `reorder()` relabels the whole structure in BFS order.
- **O(1)-reset visited tracking** — epoch-tagged visited buffers, recycled through a pool so
  concurrent queries never share state and nothing is memset between queries.
- **Binary serialization** — versioned single-file format; load round-trips to bit-identical
  search results (including after `reorder()`).
- **pybind11 bindings** — zero-copy numpy input, GIL released during build and search,
  multi-threaded batch queries.

## Build

Requires a C++17 compiler (MSVC, GCC, or Clang) and Python ≥ 3.9.

```bash
pip install .                      # builds the extension via scikit-build-core + CMake
python -m pytest tests/           # Python test suite
python bench/bench.py             # recall/QPS sweep vs hnswlib + FAISS (pip install .[bench])
```

Native tests without Python:

```bash
cmake -B build -DPROXIMA_BUILD_TESTS=ON -DPROXIMA_BUILD_PYTHON=OFF
cmake --build build --config Release && ctest --test-dir build -C Release
```

## Design notes

**Why re-rank instead of trusting the codes?** Quantization error is fine for *steering* the walk
(the graph is robust to small distance perturbations) but fatal for the *final ranking* — once two
true neighbors are separated by less than the quantization step, no amount of search effort can
order them correctly from codes alone. That is visible in the benchmark as FAISS HNSWSQ's recall
ceiling. Splitting the two roles — int8 for navigation, float32 for judgment — costs only `ef`
extra float distances per query and removes the ceiling entirely.

**Why a global scale (not per-dimension)?** With one shared scale, the integer distance between
any two codes is a monotone function of the quantized metric, so the traversal can compare raw
`int32` accumulator values directly. Per-dimension scales buy fidelity but force per-lane float
rescaling in the kernel's inner loop — exactly the conversion cost the fast lane exists to avoid.
The re-rank step absorbs the fidelity loss instead.

**Why the selection heuristic matters.** Taking the M *nearest* candidates as neighbors clusters
edges in one direction and disconnects regions; Algorithm 4 keeps a candidate only if it is closer
to the query than to anything already selected, which preserves long-range "highway" edges. This
single function is worth more recall than any ef tuning.

**Single-writer model.** Inserts are single-threaded by design (no per-node locks yet); queries
are read-only and safely run from many threads once writes stop.

## Honest limitations

- **SQ8 at very low ef is weaker** — with a tiny candidate pool there is little for the re-rank to
  repair, so the float path wins below ~0.9 recall targets. The fast lane is built for the
  high-recall regime.
- No deletions or in-place updates (same as FAISS `IndexHNSWFlat`).
- No concurrent inserts yet (hnswlib has them).
- Global-scale SQ8 is outlier-sensitive; per-dimension affine codes + a fused re-rank are the
  obvious next step.
- Runtime SIMD dispatch not implemented — AVX2 is a compile-time choice.

## License

MIT
