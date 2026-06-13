# How proxima works — a complete guide from zero

This document assumes you know basic programming and nothing else. By the end you'll understand
what vector search is, how the HNSW algorithm works, exactly what proxima implements, what its two
original optimizations do, and how to read the benchmark. Grab a coffee — this is the whole story.

---

## Part 1: The problem

### 1.1 Computers compare numbers, not meaning

How does Spotify find songs that *sound like* the one you're playing? How does ChatGPT-style
retrieval find documents *about the same topic* as your question, even when they share no words?

The trick used everywhere today: a machine-learning model (an *embedding model*) converts each
item — a song, a sentence, a photo — into a list of numbers called a **vector** (also called an
*embedding*). Typically 128 to 1,536 numbers per item.

```
"How do I reset my password?"   →  [0.12, -0.83, 0.45, ..., 0.07]   (128 numbers)
"Steps to recover my account"   →  [0.10, -0.79, 0.51, ..., 0.02]   (128 numbers)
"Best pizza in San Jose"        →  [-0.91, 0.33, -0.24, ..., 0.66]  (128 numbers)
```

The model is trained so that **similar meaning ⇒ nearby vectors**. The first two sentences above
land close together; the pizza one lands far away.

### 1.2 "Close" means distance

Treat each vector as a point in space (a 128-dimensional space — impossible to picture, but the
math is the same as 2D). The standard measure is **Euclidean (L2) distance** — the straight-line
distance, computed exactly like the Pythagorean theorem, just with 128 terms instead of 2:

```
distance²(a, b) = (a₁-b₁)² + (a₂-b₂)² + ... + (a₁₂₈-b₁₂₈)²
```

So the whole "find similar things" problem becomes geometry:

> **Given a query point, find the k points in my collection closest to it.**
> This is called **k-nearest-neighbor (k-NN) search**, and it is the engine inside every
> vector database (Pinecone, Weaviate, pgvector, ...), every RAG system, and most
> recommendation engines.

### 1.3 Why the obvious solution dies at scale

The obvious solution: compute the distance from the query to *every* point, keep the k smallest.
This is **brute force**, and it's perfectly correct.

The cost: for 1 million vectors of 128 floats, one query reads 1M × 512 bytes = **half a
gigabyte** of memory and does 128 million multiplications. That's tens of milliseconds for *one*
query on one core. A search service handling thousands of queries per second can't afford it.

### 1.4 The deal: trade a sliver of accuracy for 100× speed

**Approximate nearest neighbor (ANN)** search returns the true neighbors *most* of the time.
The accuracy measure is **recall@k**: if the true 10 nearest neighbors are {A..J} and we return 9
of them plus one near-miss, recall@10 = 0.9.

In practice, embeddings are themselves approximations of meaning, so recall 0.99 is
indistinguishable from perfect for users — and ANN delivers it 100–1000× faster than brute force.
HNSW is the most successful ANN algorithm, and it's what proxima implements.

---

## Part 2: The HNSW algorithm

### 2.1 Idea 1 — search by walking a graph

Connect each point to a handful of its near neighbors, forming a graph. To search: start
anywhere, look at your current node's neighbors, **hop to whichever neighbor is closest to the
query**, repeat until no neighbor is closer than where you stand. This is **greedy search**.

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

Each hop roughly halves the remaining distance, so you reach the neighborhood of the query in
**O(log n)** hops instead of looking at all n points. Two problems remain:

1. **Long distances are slow to cross** if all edges are short — like crossing the US on
   neighborhood streets.
2. **Greedy gets stuck** in local minima: every neighbor is worse, but the true nearest neighbor
   is two hops away.

### 2.2 Idea 2 — highways: the *Hierarchical* part

Fix problem 1 the way road networks do: build **layers of express routes**. This is exactly a
*skip list* applied to a graph, and it's what the H in HNSW (Hierarchical Navigable Small World)
means:

```
Layer 2:   o ─────────────────────── o                 ← 2 nodes, continent-scale hops
           │                         │
Layer 1:   o ───────── o ─────────── o ────── o        ← ~6% of nodes, regional hops
           │           │             │        │
Layer 0:   o ─ o ─ o ─ o ─ o ─ o ─ o ─ o ─ o ─ o       ← ALL nodes, street-level hops
                                 ▲
                            every point lives here
```

Every node exists on layer 0. A random ~1/M of nodes are *also* on layer 1, ~1/M² on layer 2, and
so on (M ≈ 16). Which layer a new node reaches is a lottery drawn at insert time:
`level = floor(-ln(uniform(0,1)) × 1/ln(M))` — like flipping a biased coin and counting how many
times in a row it comes up heads.

**Search descends like a GPS route planner:** take highways while far away, exit to smaller roads
as you get close:

```mermaid
flowchart TD
    A["Start at entry point (top layer)"] --> B["Greedy-walk layer 2<br/>until no neighbor is closer"]
    B --> C["Drop to layer 1, greedy-walk again"]
    C --> D["Drop to layer 0"]
    D --> E["Beam search with ef candidates"]
    E --> F["Return k nearest of the pool"]
```

### 2.3 Idea 3 — a beam, not a single walker

Fix problem 2 (getting stuck) on the bottom layer by widening the search from a single greedy
walker to a **beam** of the best `ef` candidates found so far (ef = "exploration factor", say 100):

- Keep two collections: *candidates to expand* (closest first) and *best ef results so far*.
- Repeatedly expand the closest unexpanded candidate: compute distances to its graph neighbors,
  insert any that beat the current worst of the best-ef.
- Stop when the closest remaining candidate is worse than the worst of the best-ef — the frontier
  can no longer improve the answer.

`ef` is **the** quality dial: bigger beam ⇒ harder to get stuck ⇒ higher recall, but more
distance computations ⇒ slower. Every recall/QPS curve in the benchmark is one index swept
across ef values.

### 2.4 Building the graph (insert)

To insert a new point P:

1. **Draw its layer** in the lottery above.
2. **Navigate** from the top down to P's layer with greedy search (as in a query).
3. On each layer from P's layer down to 0: run a beam search with `ef_construction` (like ef, but
   at build time — typically 200) to find good candidate neighbors, then **choose at most M of
   them** and connect P to those (links go both ways).
4. If a neighbor now has too many links, trim its list by the same selection rule.

**The selection rule is the soul of HNSW.** You might expect "pick the M nearest candidates" —
but that fails badly. If P sits at the edge of a dense cluster, its M nearest are all inside the
same cluster, in the same direction; the graph fragments into cliques with no routes between
regions, and greedy search can't navigate. The paper's *heuristic* (Algorithm 4) walks candidates
nearest-first and keeps a candidate **only if it's closer to P than to every neighbor already
kept** — i.e., only if no already-kept neighbor "covers" it:

```
  pick nearest M:               heuristic (what proxima does):

      ●●●                           ●●●
     ●●P●●     →  all 4 links      ●●P●●─────────────● far cluster
      ●●●         into own          ●●●        ▲
       ●          cluster;           3 local + 1 long-range "highway" edge;
                  island!            the graph stays navigable
```

One under-appreciated fact (visible in our benchmark): this single function is worth more recall
than any amount of ef tuning.

### 2.5 The three knobs, summarized

| knob | meaning | bigger ⇒ |
|---|---|---|
| `M` (16) | max links per node per layer (2M on layer 0) | better connectivity, more memory, slower build |
| `ef_construction` (200) | beam width while building | better graph quality, slower build |
| `ef` (10–640) | beam width while querying | higher recall, lower QPS — the dial you sweep |

That's HNSW. Everything in Part 2 is implemented in
[`include/proxima/hnsw.hpp`](../include/proxima/hnsw.hpp) — insert, the layer lottery, greedy
descent, beam search, the selection heuristic, and save/load.

---

## Part 3: What makes proxima different

### 3.1 The thesis: the bottleneck is memory traffic, not math

Profile an HNSW query at realistic scale and a surprise appears: the CPU isn't busy multiplying —
it's **waiting for memory**. Here's why.

Every beam-search step visits a node and computes distances to its ~32 neighbors. Each distance
needs the neighbor's full vector: at d=128, that's **512 bytes per neighbor**, and graph
neighbors are scattered randomly through memory (the insertion order has nothing to do with graph
adjacency). So each hop is a burst of random reads:

```
            CPU caches (fast)                       RAM (slow)
   ┌──────────────────────────────┐
   │  L1:   48 KB   ~1 ns         │
   │  L2:    2 MB   ~3 ns         │      100K vectors × 512 B = 51 MB  ✗ doesn't fit
   │  L3:   24 MB   ~12 ns        │      ← random reads land here ──→  ~80-100 ns each
   └──────────────────────────────┘
```

51 MB of vectors cannot live in a 24 MB L3 cache, so a large fraction of those 512-byte reads
stall on RAM at ~100 ns each — hundreds of times slower than the ~16 fused multiply-adds the
read feeds. **The distance computation is free; the bytes are expensive.**

proxima's design goal: **minimize bytes moved per hop**. Two independent attacks:

### 3.2 Attack 1 — the SQ8 fast lane: walk in int8, judge in float32

**Quantization:** squash every float (4 bytes) down to a single signed byte. Find the largest
absolute value in the dataset, divide the number line into 255 steps, and round every value to
its nearest step:

```
floats:     -31.7 ............ 0 ............ +31.7      (4 bytes each)
                 │  scale s = 31.7 / 127  │
codes:      -127 ─┴─ ... -1  0  +1 ... ─┴─ +127           (1 byte each)

x  ≈  code × s        (the error per value is at most s/2)
```

Now the whole dataset is 12.8 MB instead of 51 MB — it mostly *fits in L3*. Every hop moves 4×
fewer bytes. Better yet, the distance arithmetic stays **entirely in integers**: the AVX2
instruction `vpmaddwd` multiplies 16 int16 pairs and adds them in one go, never converting to
float inside the hot loop ([`include/proxima/quant.hpp`](../include/proxima/quant.hpp)). And
because every vector shares **one global scale**, integer distances sort in exactly the same
order as quantized real distances — comparing raw integers is enough for navigation.

**But quantized distances are slightly wrong** (rounding error), and here's the key insight —
the two jobs a distance does in HNSW have *completely different* error tolerance:

- **Steering** the walk ("which neighbor looks closest-ish?") — very tolerant. A small error
  occasionally swaps two similar candidates; the beam absorbs it and the walk still arrives.
- **Judging** the final answer ("is A or B the true 7th-nearest?") — zero tolerance. Once two
  true neighbors differ by less than the rounding error, codes *cannot* order them, and no
  amount of extra searching fixes it.

So proxima splits the roles:

```mermaid
flowchart LR
    Q[query] --> E[encode query<br/>to int8 once]
    E --> W["walk the graph on int8 codes<br/>(4x fewer bytes/hop, vpmaddwd)"]
    W --> P["candidate pool<br/>(ef nodes)"]
    P --> R["re-rank pool with exact<br/>float32 distances"]
    R --> K["top-k — distances exact"]
```

The re-rank costs only `ef` extra float distances (~100) per query — trivial next to the
thousands of traversal distances it just made 4× cheaper.

**The proof this split matters** is in the benchmark: FAISS's `IndexHNSWSQ` uses the *same* 8-bit
codes but ranks results by quantized distances (it also decodes each code back to floats to
compute distances — paying conversion cost without the integer-math win). Its recall **flatlines
at 0.902** — more ef does nothing, the errors are baked in. proxima-sq8 walks on the same-sized
codes but judges in float32: it reaches **0.9996, the identical ceiling as full-float indexes**,
while being the fastest index on the chart.

*Honest caveat:* at very small ef (≈10), the pool is too small for the re-rank to repair, so the
float path wins below ~0.9 recall. The fast lane is built for the high-recall regime — which is
where production systems run.

### 3.3 Attack 2 — `reorder()`: put graph neighbors next to each other in memory

Vectors are stored in insertion order, which is random with respect to the graph. After the index
is built, proxima can **renumber every node in breadth-first order from the entry point**, so
nodes that get visited together sit next to each other in memory:

```
before (insertion order):              after reorder() (BFS order):

  id:    0    1    2    3    4           id:    0    1    2    3    4
       [v₀] [v₁] [v₂] [v₃] [v₄]               [entry][n₁] [n₂] [n₃] [n₄]
  walk: 0 → 7213 → 88 → 51002 →...       walk: 0 → 1 → 3 → 9 → 27 → ...
        cache miss on every hop                neighbors share cache lines,
                                               prefetcher can keep up
```

It's a **pure permutation** — the graph and the answers are bit-for-bit identical (the test suite
asserts this) — queries just stop missing cache as often. One call: `index.reorder()`.

Together: reorder cuts *misses per hop*, SQ8 cuts *bytes per miss*. That compounding is why the
orange curve sits on top of the benchmark chart.

---

## Part 4: Reading the benchmark

![recall vs QPS](../bench/results/recall_qps.png)

- **Axes:** x = recall@10 (accuracy), y = queries/second on one CPU core, log scale.
  **Up and to the right is better.**
- **Each line** is one index; **each dot** is one ef value (10 → 640, left to right). Raising ef
  slides you along the line: more accuracy, less speed.
- **How to compare fairly:** pick a recall target (say 0.99) and read vertically — whichever
  line is highest serves that accuracy cheapest. Comparing at equal recall ("iso-recall") is the
  only fair comparison; quoting QPS alone is meaningless because any index can be fast at low
  accuracy.
- **What to see:** `proxima-sq8` (orange) is highest at every recall above ~0.95 — about 1.65×
  proxima's own float path, 1.8× hnswlib, 2.4× FAISS HNSWFlat at ≈0.999. `faiss-sq8` (purple)
  shows the missing-re-rank failure: its line bends into a **vertical wall at 0.902** — spending
  more time gains zero accuracy, because quantized ranking has a hard ceiling.
- Same data, same parameters (M=16, efC=200), all builds and queries single-threaded, ground
  truth by exact brute force. Reproduce: `python bench/bench.py`.

---

## Part 5: Tour of the code

| file | what's in it |
|---|---|
| [`include/proxima/hnsw.hpp`](../include/proxima/hnsw.hpp) | the index: insert, layer lottery, greedy descent, beam search (templated so float32 and int8 share one implementation), Algorithm-4 selection, `reorder()`, SQ8 search, save/load |
| [`include/proxima/distance.hpp`](../include/proxima/distance.hpp) | float32 L2 / dot-product kernels, AVX2+FMA with scalar fallback |
| [`include/proxima/quant.hpp`](../include/proxima/quant.hpp) | SQ8 encoder + integer-domain L2/dot kernels (`vpmaddwd`) |
| [`bindings/pymodule.cpp`](../bindings/pymodule.cpp) | pybind11 layer: numpy in/out, GIL released, threaded batch queries |
| [`tests/`](../tests) | pytest suite (recall vs brute force, exactness, reorder invariance) + native C++ smoke test |
| [`bench/bench.py`](../bench/bench.py) | the 5-way benchmark harness |

Design details worth knowing (they come up in interviews):

- **Flat adjacency for layer 0** — all neighbor lists live in one contiguous array with fixed
  stride (`[count, id…]` cells), not per-node heap allocations: one pointer add to find any
  node's neighbors, predictable access for the prefetcher.
- **Epoch-tagged visited set** — beam search must remember visited nodes; clearing a 100K-entry
  array per query would cost more than the search. Instead each entry stores the epoch number of
  its last visit and a query just increments the epoch: O(1) reset. A mutex-guarded pool hands
  each concurrent query its own buffer.
- **Two accumulators in every SIMD kernel** — consecutive FMAs into one register serialize on its
  latency (~4 cycles); alternating between two independent accumulators lets the CPU overlap them.

## Glossary

| term | meaning |
|---|---|
| vector / embedding | list of floats representing an item's meaning; near = similar |
| k-NN | the k nearest vectors to a query |
| ANN | approximate k-NN: almost always right, vastly faster |
| recall@k | fraction of the true k nearest actually returned |
| QPS | queries per second |
| iso-recall | comparing speeds at equal recall — the only fair comparison |
| HNSW | Hierarchical Navigable Small World — layered graph ANN algorithm |
| M / ef_construction / ef | links per node / build beam width / query beam width |
| beam search | greedy search widened to the best-ef frontier |
| SQ8 | scalar quantization to 8-bit integers (4 bytes → 1 byte per dimension) |
| re-rank | recomputing the candidate pool's distances exactly before answering |
| `vpmaddwd` | AVX2 instruction: 16 int16 multiplies + pairwise adds, in one go |
| recall ceiling | best recall an index can reach regardless of ef |

## Further reading

- Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search using
  Hierarchical Navigable Small World graphs*, TPAMI 2018 — [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
- [hnswlib](https://github.com/nmslib/hnswlib) — the reference implementation
- [FAISS wiki](https://github.com/facebookresearch/faiss/wiki) — the broader ANN design space (IVF, PQ, GPU)
- [ann-benchmarks.com](https://ann-benchmarks.com) — standardized ANN comparisons
