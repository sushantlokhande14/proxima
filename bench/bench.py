"""Recall/QPS benchmark: hnswlite vs hnswlib vs FAISS (HNSWFlat).

Everything runs single-threaded (build and search) for a fair comparison.
Usage:
    python bench/bench.py --n 100000 --d 128 --nq 1000 --k 10
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def make_data(n, d, n_centers=100, seed=42):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 10, size=(n_centers, d)).astype(np.float32)
    assign = rng.integers(0, n_centers, size=n)
    return (centers[assign] + rng.normal(0, 1, size=(n, d))).astype(np.float32)


def ground_truth(data, queries, k, chunk=100):
    """Exact top-k by L2, chunked so the distance matrix stays small."""
    norms = (data**2).sum(1)
    out = np.empty((len(queries), k), dtype=np.int64)
    for i in range(0, len(queries), chunk):
        q = queries[i : i + chunk]
        d = norms[None, :] - 2.0 * (q @ data.T)  # + |q|^2, constant per row
        idx = np.argpartition(d, k, axis=1)[:, :k]
        row_d = np.take_along_axis(d, idx, axis=1)
        out[i : i + chunk] = np.take_along_axis(idx, np.argsort(row_d, axis=1), axis=1)
    return out


def recall(found, truth):
    hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth))
    return hits / truth.size


class HnswliteRunner:
    name = "hnswlite"

    def build(self, data, M, efc):
        import hnswlite

        self.idx = hnswlite.Index(
            dim=data.shape[1], space="l2", M=M, ef_construction=efc,
            max_elements=len(data), seed=42,
        )
        self.idx.add(data)

    def query(self, queries, k, ef):
        labels, _ = self.idx.search(queries, k=k, ef=ef, num_threads=1)
        return labels


class HnswliteSQ8Runner(HnswliteRunner):
    """The full fast lane: BFS cache reordering + int8 traversal + exact re-rank."""

    name = "hnswlite-sq8"

    def build(self, data, M, efc):
        super().build(data, M, efc)
        self.idx.reorder()

    def query(self, queries, k, ef):
        labels, _ = self.idx.search(queries, k=k, ef=ef, num_threads=1, mode="sq8")
        return labels


class HnswlibRunner:
    name = "hnswlib"

    def build(self, data, M, efc):
        import hnswlib

        self.idx = hnswlib.Index(space="l2", dim=data.shape[1])
        self.idx.init_index(max_elements=len(data), M=M, ef_construction=efc,
                            random_seed=42)
        self.idx.add_items(data, num_threads=1)

    def query(self, queries, k, ef):
        self.idx.set_ef(ef)
        labels, _ = self.idx.knn_query(queries, k=k, num_threads=1)
        return labels


class FaissRunner:
    name = "faiss"

    def build(self, data, M, efc):
        import faiss

        faiss.omp_set_num_threads(1)
        self.idx = faiss.IndexHNSWFlat(data.shape[1], M)
        self.idx.hnsw.efConstruction = efc
        self.idx.add(data)

    def query(self, queries, k, ef):
        self.idx.hnsw.efSearch = ef
        _, labels = self.idx.search(queries, k)
        return labels


class FaissSQ8Runner:
    """FAISS HNSW over SQ8 codes — decodes to float per distance, no re-rank."""

    name = "faiss-sq8"

    def build(self, data, M, efc):
        import faiss

        faiss.omp_set_num_threads(1)
        self.idx = faiss.IndexHNSWSQ(data.shape[1], faiss.ScalarQuantizer.QT_8bit, M)
        self.idx.hnsw.efConstruction = efc
        self.idx.train(data)
        self.idx.add(data)

    def query(self, queries, k, ef):
        self.idx.hnsw.efSearch = ef
        _, labels = self.idx.search(queries, k)
        return labels


RUNNERS = {r.name: r for r in (HnswliteRunner, HnswliteSQ8Runner, HnswlibRunner,
                               FaissRunner, FaissSQ8Runner)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--nq", type=int, default=1000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--efc", type=int, default=200)
    ap.add_argument("--efs", default="10,20,40,80,160,320,640")
    ap.add_argument("--libs", default="hnswlite,hnswlite-sq8,hnswlib,faiss,faiss-sq8")
    ap.add_argument("--out", default=str(Path(__file__).parent / "results"))
    args = ap.parse_args()

    efs = [int(x) for x in args.efs.split(",")]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"data: {args.n} x {args.d} float32, {args.nq} queries, k={args.k}")
    # Hold out nq in-distribution points as queries (standard ANN methodology).
    pool = make_data(args.n + args.nq, args.d)
    data, queries = pool[: args.n], pool[args.n :]
    print("computing exact ground truth...", flush=True)
    t0 = time.perf_counter()
    truth = ground_truth(data, queries, args.k)
    print(f"ground truth: {time.perf_counter() - t0:.1f}s")

    results = {"params": vars(args), "libs": {}}
    for lib in args.libs.split(","):
        runner = RUNNERS[lib]()
        print(f"\n[{lib}] building (M={args.M}, efC={args.efc}, 1 thread)...",
              flush=True)
        t0 = time.perf_counter()
        runner.build(data, args.M, args.efc)
        build_s = time.perf_counter() - t0
        print(f"[{lib}] build: {build_s:.1f}s")

        rows = []
        for ef in efs:
            runner.query(queries[:100], args.k, ef)  # warmup
            t0 = time.perf_counter()
            labels = runner.query(queries, args.k, ef)
            dt = time.perf_counter() - t0
            r = recall(labels, truth)
            rows.append({"ef": ef, "recall": r, "qps": len(queries) / dt})
            print(f"[{lib}] ef={ef:4d}  recall@{args.k}={r:.4f}  "
                  f"qps={len(queries)/dt:8.0f}", flush=True)
        results["libs"][lib] = {"build_seconds": build_s, "sweep": rows}

    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    plot(results, out_dir, args)
    table(results, out_dir, args)
    print(f"\nwrote {out_dir / 'results.json'}, recall_qps.png, results.md")


def plot(results, out_dir, args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    for lib, res in results["libs"].items():
        xs = [r["recall"] for r in res["sweep"]]
        ys = [r["qps"] for r in res["sweep"]]
        ax.plot(xs, ys, marker="o", label=f"{lib} (build {res['build_seconds']:.0f}s)")
    ax.set_yscale("log")
    ax.set_xlabel(f"recall@{args.k}")
    ax.set_ylabel("queries/second (single thread)")
    ax.set_title(f"{args.n:,} x {args.d}d float32, M={args.M}, efC={args.efc}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "recall_qps.png", dpi=150)


def table(results, out_dir, args):
    lines = [
        f"### {args.n:,} vectors x {args.d}d, k={args.k}, M={args.M}, "
        f"efConstruction={args.efc}, single-threaded\n",
        "| lib | build (s) | " + " | ".join(f"ef={r['ef']}" for r in
            next(iter(results["libs"].values()))["sweep"]) + " |",
    ]
    lines.append("|---" * (2 + len(results["params"]["efs"].split(","))) + "|")
    for lib, res in results["libs"].items():
        cells = [f"{r['recall']:.3f} / {r['qps']:,.0f}" for r in res["sweep"]]
        lines.append(f"| {lib} | {res['build_seconds']:.0f} | " + " | ".join(cells) + " |")
    lines.append("\ncell = recall@10 / QPS")
    (out_dir / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
