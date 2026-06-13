// Native smoke test: recall vs brute force on random clustered data,
// plus save/load round-trip. Exits non-zero on failure.
#include <hnswlite/hnsw.hpp>

#include <cstdio>
#include <random>
#include <vector>

namespace {

struct Dataset {
    std::size_t n, dim;
    std::vector<float> data;
};

Dataset make_clustered(std::size_t n, std::size_t dim, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> noise(0.f, 1.f);
    std::uniform_int_distribution<int> pick(0, 49);
    std::vector<std::vector<float>> centers(50, std::vector<float>(dim));
    std::normal_distribution<float> spread(0.f, 10.f);
    for (auto& c : centers)
        for (auto& x : c) x = spread(rng);

    Dataset ds{n, dim, std::vector<float>(n * dim)};
    for (std::size_t i = 0; i < n; ++i) {
        const auto& c = centers[pick(rng)];
        for (std::size_t j = 0; j < dim; ++j)
            ds.data[i * dim + j] = c[j] + noise(rng);
    }
    return ds;
}

std::vector<std::uint64_t> brute_knn(const Dataset& ds, const float* q, std::size_t k) {
    std::vector<std::pair<float, std::uint64_t>> all(ds.n);
    for (std::size_t i = 0; i < ds.n; ++i)
        all[i] = {hnswlite::l2_sq(q, &ds.data[i * ds.dim], ds.dim), i};
    std::partial_sort(all.begin(), all.begin() + k, all.end());
    std::vector<std::uint64_t> ids(k);
    for (std::size_t i = 0; i < k; ++i) ids[i] = all[i].second;
    return ids;
}

double recall_at_k(const hnswlite::Index& idx, const Dataset& ds,
                   const std::vector<float>& queries, std::size_t nq,
                   std::size_t k, std::size_t ef) {
    std::size_t hits = 0;
    for (std::size_t qi = 0; qi < nq; ++qi) {
        const float* q = &queries[qi * ds.dim];
        auto truth = brute_knn(ds, q, k);
        auto got = idx.search(q, k, ef);
        for (const auto& [d, label] : got)
            for (auto t : truth)
                if (label == t) { ++hits; break; }
    }
    return double(hits) / double(nq * k);
}

} // namespace

int main() {
    constexpr std::size_t N = 5000, DIM = 32, NQ = 50, K = 10;
    std::printf("simd: %s\n", hnswlite::simd_enabled() ? "AVX2" : "scalar");

    auto ds = make_clustered(N, DIM, 42);
    auto qs = make_clustered(NQ, DIM, 7);

    hnswlite::Index idx(hnswlite::Space::L2, DIM, N, /*M=*/16, /*efc=*/200);
    for (std::size_t i = 0; i < N; ++i) idx.add(&ds.data[i * DIM], i);
    std::printf("built: %zu vectors, max level %d\n", idx.size(), idx.max_level());

    const double recall = recall_at_k(idx, ds, qs.data, NQ, K, /*ef=*/100);
    std::printf("recall@%zu (ef=100): %.4f\n", K, recall);
    if (recall < 0.95) {
        std::printf("FAIL: recall too low\n");
        return 1;
    }

    // Self-query: every indexed point must find itself at k=1 with high ef.
    std::size_t self_hits = 0;
    for (std::size_t i = 0; i < 200; ++i) {
        auto r = idx.search(&ds.data[i * DIM], 1, 100);
        if (!r.empty() && r[0].second == i) ++self_hits;
    }
    std::printf("self-recall@1: %zu/200\n", self_hits);
    if (self_hits < 198) {
        std::printf("FAIL: self-recall too low\n");
        return 1;
    }

    // Save/load round-trip must return identical results.
    idx.save("smoke_index.bin");
    auto idx2 = hnswlite::Index::load("smoke_index.bin");
    for (std::size_t qi = 0; qi < NQ; ++qi) {
        auto a = idx.search(&qs.data[qi * DIM], K, 100);
        auto b = idx2.search(&qs.data[qi * DIM], K, 100);
        if (a != b) {
            std::printf("FAIL: save/load mismatch at query %zu\n", qi);
            return 1;
        }
    }
    std::printf("save/load round-trip: OK\n");

    // SQ8 fast lane: recall must stay close to float traversal, and the
    // re-ranked distances must be exact float distances.
    idx.build_sq8();
    const double recall_sq8 = [&] {
        std::size_t hits = 0;
        for (std::size_t qi = 0; qi < NQ; ++qi) {
            const float* q = &qs.data[qi * DIM];
            auto truth = brute_knn(ds, q, K);
            auto got = idx.search_sq8(q, K, 100);
            for (const auto& [d, label] : got)
                for (auto t : truth)
                    if (label == t) { ++hits; break; }
        }
        return double(hits) / double(NQ * K);
    }();
    std::printf("sq8 recall@%zu (ef=100): %.4f\n", K, recall_sq8);
    if (recall_sq8 < recall - 0.05) {
        std::printf("FAIL: sq8 recall dropped too far below float recall\n");
        return 1;
    }
    {
        auto f = idx.search(&qs.data[0], K, 100);
        auto s = idx.search_sq8(&qs.data[0], K, 100);
        for (const auto& [d, label] : s) {
            const float exact = hnswlite::l2_sq(&qs.data[0],
                                                &ds.data[label * DIM], DIM);
            if (std::abs(d - exact) > 1e-3f) {
                std::printf("FAIL: sq8 distance not exact after re-rank\n");
                return 1;
            }
        }
    }

    // reorder() is a pure permutation: identical results before/after.
    std::vector<std::vector<std::pair<float, std::uint64_t>>> before(NQ);
    for (std::size_t qi = 0; qi < NQ; ++qi)
        before[qi] = idx.search(&qs.data[qi * DIM], K, 100);
    idx.reorder();
    for (std::size_t qi = 0; qi < NQ; ++qi) {
        if (idx.search(&qs.data[qi * DIM], K, 100) != before[qi]) {
            std::printf("FAIL: reorder changed search results at query %zu\n", qi);
            return 1;
        }
    }
    idx.build_sq8();                          // codes invalidated by reorder
    if (idx.search_sq8(&qs.data[0], K, 100).empty()) {
        std::printf("FAIL: sq8 search broken after reorder\n");
        return 1;
    }
    std::printf("sq8 + reorder: OK\n");

    std::printf("PASS\n");
    return 0;
}
