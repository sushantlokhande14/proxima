# How proxima works

This is the long version, written for someone who hasn't seen vector search before. By the end
you should know what the problem is, how HNSW solves it, what proxima does differently, and how to
read the benchmark.

---

## Part 1: the problem

### What a vector is

Say you want to find documents about the same topic as a question, even when they don't share any
words. The trick almost everything uses now is to run each piece of text (or image, or song)
through a machine-learning model that turns it into a list of numbers, called a vector or an
embedding. Usually a few hundred to a couple thousand numbers.

```
"How do I reset my password?"   →  [0.12, -0.83, 0.45, ..., 0.07]   (128 numbers)
"Steps to recover my account"   →  [0.10, -0.79, 0.51, ..., 0.02]   (128 numbers)
"Best pizza in San Jose"        →  [-0.91, 0.33, -0.24, ..., 0.66]  (128 numbers)
```

The model is trained so that things with similar meaning get similar numbers. The first two
sentences land close together; the pizza one lands far away.

### "Close" means distance

If you treat each vector as a point in space (128-dimensional space, which you can't picture, but
the math is the same as in 2D), then "similar" becomes "nearby," and you can measure it. The usual
measure is straight-line distance, the Pythagorean theorem with more terms:

```
distance²(a, b) = (a₁-b₁)² + (a₂-b₂)² + ... + (a₁₂₈-b₁₂₈)²
```

So "find similar things" turns into geometry: given a query point, find the k points closest to
it. That's called k-nearest-neighbor (k-NN) search, and it's the core of every vector database
(Pinecone, Weaviate, pgvector), every RAG system, and most recommendation engines.

### Why the obvious approach doesn't scale

You could just measure the query against every point and keep the closest k. That's correct, and
it's what "brute force" means. The problem is the cost. A million vectors of 128 floats is half a
gigabyte to read for a single query, plus 128 million multiplications. On one core that's tens of
milliseconds per query. A service answering thousands of queries a second can't pay that.

### The trade

Approximate nearest neighbor (ANN) search gives up exactness for speed. Instead of always
returning the true closest k, it returns them almost always. You measure how often with recall@k:
if the true 10 nearest are A through J and you return 9 of them plus one near-miss, that's 0.9
recall.

In practice the embeddings are already approximations of meaning, so 0.99 recall is
indistinguishable from perfect to a user, and ANN gets there 100 to 1000 times faster than brute
force. HNSW is the most widely used ANN method, and it's what proxima implements.

---

## Part 2: the HNSW algorithm

### Searching by walking a graph

Connect each point to a few of its nearest neighbors so the whole set forms a graph. To search,
start at some node, look at its neighbors, move to whichever one is closest to the query, and
repeat until none of the neighbors is closer than where you already are. This is greedy search.

```mermaid
graph LR
    S((start)) --- A((A))
    S --- B((B))
    A --- C((C))
    B --- C
    B --- D((D))
    C --- E((E))
    D --- E
    E --- T((target<br/>area))
    D --- T
    style S fill:#fdd
    style T fill:#dfd
    linkStyle 1 stroke:#e33,stroke-width:3px
    linkStyle 4 stroke:#e33,stroke-width:3px
    linkStyle 6 stroke:#e33,stroke-width:3px
```

Each step roughly halves the distance you have left, so you reach the query's neighborhood in
about O(log n) steps instead of scanning all n points. Two things still go wrong:

1. If every edge is short, crossing a long distance takes many steps. It's like driving across the
   country on residential streets.
2. Greedy search can get stuck. Every neighbor looks worse than where you are, but the real
   nearest point is a couple of hops past them.

### Layers, for the long jumps

The fix for slow long-distance travel is the one road networks use: add express layers on top.
This is a skip list applied to a graph, and it's the "hierarchical" in HNSW (Hierarchical
Navigable Small World).

```
Layer 2:   o ─────────────────────── o                 ← 2 nodes, continent-scale hops
           │                         │
Layer 1:   o ───────── o ─────────── o ────── o        ← ~6% of nodes, regional hops
           │           │             │        │
Layer 0:   o ─ o ─ o ─ o ─ o ─ o ─ o ─ o ─ o ─ o       ← ALL nodes, street-level hops
                                 ▲
                            every point lives here
```

Every node is on layer 0. A random ~1/M of them are also on layer 1, ~1/M² on layer 2, and so on
(M is around 16). A node's top layer is picked randomly when it's inserted, with the formula
`level = floor(-ln(uniform(0,1)) / ln(M))`. That's like flipping a biased coin and counting how
many times in a row it comes up heads, so higher layers get exponentially rarer.

Search starts at the top and works down, like a route planner that uses highways while you're far
away and smaller roads as you get close.

```mermaid
flowchart TD
    A["Start at entry point (top layer)"] --> B["Greedy-walk layer 2<br/>until no neighbor is closer"]
    B --> C["Drop to layer 1, greedy-walk again"]
    C --> D["Drop to layer 0"]
    D --> E["Beam search with ef candidates"]
    E --> F["Return k nearest of the pool"]
```

### A beam instead of one walker

The fix for getting stuck is to widen the bottom-layer search from a single walker to a group of
the best `ef` candidates so far (ef is just a number you pick, say 100). You keep two sets:
candidates you still want to expand, and the best ef you've found. You repeatedly take the closest
unexpanded candidate, look at its neighbors, and add any that beat your current worst. You stop
when the nearest thing left to explore is worse than the worst you're already keeping, because at
that point it can't improve the answer.

ef is the main quality knob. Bigger means less chance of getting stuck and higher recall, but more
distance computations and slower queries. Every curve in the benchmark is one index run across a
range of ef values.

### Building the graph

To insert a point P:

1. Pick its top layer randomly.
2. Greedy-search from the top down to that layer, the same way a query does.
3. On each layer from P's down to 0, run a beam search (with `ef_construction`, the build-time
   version of ef, usually 200) to find good neighbors, pick up to M of them, and link P to those
   both ways.
4. If that pushes a neighbor over its link limit, trim its list with the same rule.

That rule is the important part. You'd think you should connect P to its M nearest candidates, but
that fails. If P is on the edge of a dense cluster, its nearest neighbors are all inside that
cluster, all in one direction, and the graph breaks into islands that greedy search can't move
between. The paper's heuristic walks the candidates nearest-first and keeps one only if it's
closer to P than to any neighbor already kept, which leaves some long-range links in place:

```
  pick nearest M:               heuristic (what proxima does):

      ●●●                           ●●●
     ●●P●●     →  all 4 links      ●●P●●─────────────● far cluster
      ●●●         into own          ●●●        ▲
       ●          cluster;           3 local + 1 long-range "highway" edge;
                  island!            the graph stays navigable
```

In the benchmark this one function mattered more to recall than any ef tuning.

### The three knobs

| knob | meaning | bigger means |
|---|---|---|
| `M` (16) | max links per node per layer (2M on layer 0) | better connectivity, more memory, slower build |
| `ef_construction` (200) | beam width while building | better graph quality, slower build |
| `ef` (10–640) | beam width while querying | higher recall, lower QPS; the dial you sweep |

That's HNSW. All of it is in [`include/proxima/hnsw.hpp`](../include/proxima/hnsw.hpp): insert,
the random layers, greedy descent, beam search, the selection heuristic, and save/load.

---

## Part 3: what proxima does differently

### The bottleneck is memory, not math

If you profile an HNSW query on a big index, the CPU mostly isn't multiplying. It's waiting for
memory. Here's why.

Each beam step visits a node and computes distances to its ~32 neighbors. Every distance needs
that neighbor's full vector, which is 512 bytes at 128 dimensions, and the neighbors are scattered
randomly through memory because the order things were inserted has nothing to do with who's
adjacent in the graph. So each step is a burst of random reads.

```
            CPU caches (fast)                       RAM (slow)
   ┌──────────────────────────────┐
   │  L1:   48 KB   ~1 ns         │
   │  L2:    2 MB   ~3 ns         │      100K vectors × 512 B = 51 MB  ✗ doesn't fit
   │  L3:   24 MB   ~12 ns        │      ← random reads land here ──→  ~80-100 ns each
   └──────────────────────────────┘
```

51 MB of vectors doesn't fit in a 24 MB L3 cache, so a lot of those 512-byte reads miss and wait
on RAM at around 100 ns each. That's hundreds of times slower than the ~16 multiply-adds the read
feeds. The distance math is basically free; the bytes are what cost. So the goal is to move fewer
bytes per step, and proxima does it two ways.

### int8 traversal with a float re-rank

Quantizing means squashing each float (4 bytes) down to one signed byte. Find the largest absolute
value in the data, split the range into 255 steps, and round every number to the nearest step.

```
floats:     -31.7 ............ 0 ............ +31.7      (4 bytes each)
                 │  scale s = 31.7 / 127  │
codes:      -127 ─┴─ ... -1  0  +1 ... ─┴─ +127           (1 byte each)

x  ≈  code × s        (the error per value is at most s/2)
```

Now the whole dataset is 12.8 MB instead of 51, so it mostly fits in cache, and every step moves a
quarter the bytes. The distance math stays in integers too: the AVX2 instruction `vpmaddwd`
multiplies 16 pairs and sums them in one go without ever converting to float
([`include/proxima/quant.hpp`](../include/proxima/quant.hpp)). And because every vector shares one
scale, the integer distances sort in the same order as the real ones, so plain integer
comparisons are enough to navigate.

The catch is that quantized distances are slightly off. But the two jobs a distance does in HNSW
have very different tolerances:

- Picking which neighbor to step toward is forgiving. A small error occasionally swaps two similar
  candidates, and the search still arrives.
- Deciding the final ranking is not forgiving. Once two real neighbors are closer to each other
  than the rounding error, the codes can't order them, and searching longer won't fix it.

So proxima uses int8 for the first job and float32 for the second. Walk on the codes, then
recompute the final shortlist exactly.

```mermaid
flowchart LR
    Q[query] --> E[encode query<br/>to int8 once]
    E --> W["walk the graph on int8 codes<br/>(4x fewer bytes/hop, vpmaddwd)"]
    W --> P["candidate pool<br/>(ef nodes)"]
    P --> R["re-rank pool with exact<br/>float32 distances"]
    R --> K["top-k, distances exact"]
```

The re-rank is only about `ef` extra float distances per query (~100), which is nothing next to
the thousands of traversal distances it just made cheaper.

You can see this matters in the benchmark. FAISS's `IndexHNSWSQ` uses the same 8-bit codes but
ranks straight from them, and it decodes each code back to float to do it, so it pays the
conversion cost without getting the integer-math win. Its recall stops at 0.902 and more searching
doesn't help. proxima walks on the same-size codes but ranks in float, and reaches 0.9996, the
same as the full-float indexes, while being the fastest index on the chart.

One caveat: at very small ef the shortlist is too short for the re-rank to fix much, so the plain
float path wins under about 0.9 recall. The int8 path is built for the high-recall range, which is
where you usually run in production.

### reorder(): put neighbors next to each other

Vectors are stored in the order they were added, which is random relative to the graph. Once the
index is built, proxima can renumber the nodes in breadth-first order from the entry point, so
nodes that get visited together end up next to each other in memory.

```
before (insertion order):              after reorder() (BFS order):

  id:    0    1    2    3    4           id:    0    1    2    3    4
       [v₀] [v₁] [v₂] [v₃] [v₄]               [entry][n₁] [n₂] [n₃] [n₄]
  walk: 0 → 7213 → 88 → 51002 →...       walk: 0 → 1 → 3 → 9 → 27 → ...
        cache miss on every hop                neighbors share cache lines,
                                               prefetcher can keep up
```

It's just a relabeling, so the graph and the answers don't change (the test suite checks this).
Queries miss cache less often. It's one call: `index.reorder()`.

The two add up. reorder cuts how often you miss, int8 cuts how much each miss costs. That's why
the orange curve sits on top of the chart.

---

## Part 4: reading the benchmark

![recall vs QPS](../bench/results/recall_qps.png)

- The x-axis is recall@10 (accuracy), the y-axis is queries per second on one core, log scale. Up
  and to the right is better.
- Each line is one index. Each dot is one ef value, 10 on the left to 640 on the right. Turning ef
  up moves you right along the line: more accuracy, less speed.
- To compare fairly, pick a recall (say 0.99) and read straight up. Whichever line is highest does
  that accuracy for the least cost. Comparing at the same recall is the only fair way, because raw
  QPS means nothing on its own; anything is fast at low accuracy.
- proxima-sq8 (orange) is on top everywhere above ~0.95 recall, about 1.8× hnswlib and 2.5× FAISS
  HNSWFlat at 0.999. faiss-sq8 (purple) is the one that bends into a vertical wall at 0.902: more
  time, no more accuracy, because it ranks from the codes.
- Same data and settings for everyone, single-threaded, exact ground truth. Reproduce with
  `python bench/bench.py`.

---

## Part 5: the code

| file | what's in it |
|---|---|
| [`include/proxima/hnsw.hpp`](../include/proxima/hnsw.hpp) | the index: insert, random layers, greedy descent, beam search (templated so float32 and int8 share one implementation), the selection heuristic, `reorder()`, int8 search, save/load |
| [`include/proxima/distance.hpp`](../include/proxima/distance.hpp) | float32 L2 and dot-product kernels, AVX2+FMA with a scalar fallback |
| [`include/proxima/quant.hpp`](../include/proxima/quant.hpp) | the int8 encoder and integer L2/dot kernels (`vpmaddwd`) |
| [`bindings/pymodule.cpp`](../bindings/pymodule.cpp) | the pybind11 layer: numpy in and out, GIL released, threaded batch queries |
| [`tests/`](../tests) | pytest suite (recall vs brute force, exactness, reorder invariance) plus a native C++ smoke test |
| [`bench/bench.py`](../bench/bench.py) | the benchmark harness |

A few details worth knowing if you read the source:

- Layer 0's links live in one flat array with a fixed stride, not per-node allocations, so finding
  a node's neighbors is a single offset and the access pattern is predictable.
- The visited set uses an epoch number instead of clearing an array each query. To reset it, you
  bump the number. A small pool hands each concurrent query its own buffer.
- Every SIMD kernel uses two accumulators, because piling FMAs into one register makes each wait on
  the last; alternating between two lets the CPU overlap them.

## Glossary

| term | meaning |
|---|---|
| vector / embedding | list of floats representing an item's meaning; near = similar |
| k-NN | the k nearest vectors to a query |
| ANN | approximate k-NN: almost always right, much faster |
| recall@k | fraction of the true k nearest you actually returned |
| QPS | queries per second |
| HNSW | Hierarchical Navigable Small World, the layered-graph ANN algorithm |
| M / ef_construction / ef | links per node / build beam width / query beam width |
| beam search | greedy search widened to the best-ef frontier |
| SQ8 | scalar quantization to 8-bit integers (4 bytes down to 1 per dimension) |
| re-rank | recomputing the shortlist's distances exactly before answering |
| `vpmaddwd` | AVX2 instruction: 16 int16 multiplies and pairwise adds in one go |
| recall ceiling | the best recall an index can reach no matter how high you push ef |

## Further reading

- Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using
  Hierarchical Navigable Small World graphs*, TPAMI 2018, [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
- [hnswlib](https://github.com/nmslib/hnswlib), the reference implementation
- [FAISS wiki](https://github.com/facebookresearch/faiss/wiki) for the wider ANN design space (IVF, PQ, GPU)
- [ann-benchmarks.com](https://ann-benchmarks.com) for standardized comparisons
