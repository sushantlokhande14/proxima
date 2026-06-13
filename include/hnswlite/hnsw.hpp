// hnswlite — Hierarchical Navigable Small World index.
// Implementation of Malkov & Yashunin, "Efficient and robust approximate
// nearest neighbor search using Hierarchical Navigable Small World graphs"
// (TPAMI 2018). Single-writer; concurrent reads are safe once writes stop.
#pragma once

#include "distance.hpp"
#include "quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hnswlite {

enum class Space : std::uint8_t { L2 = 0, IP = 1, Cosine = 2 };

namespace detail {

// Reusable visited-marker buffer. Bumping the epoch invalidates all marks in
// O(1) instead of clearing the array between queries.
struct VisitedList {
    std::vector<std::uint32_t> marks;
    std::uint32_t epoch = 0;

    void reset(std::size_t n) {
        if (marks.size() < n) marks.resize(n, 0);
        if (++epoch == 0) {                 // wrapped: clear and restart
            std::fill(marks.begin(), marks.end(), 0);
            epoch = 1;
        }
    }
    bool test_and_set(std::uint32_t id) {
        if (marks[id] == epoch) return true;
        marks[id] = epoch;
        return false;
    }
};

// Pool of VisitedLists so concurrent queries don't share buffers.
class VisitedPool {
public:
    VisitedPool() = default;
    // The pool is only a buffer cache; "moving" it starts a fresh pool so the
    // (unmovable) mutex never has to travel.
    VisitedPool(VisitedPool&&) noexcept {}
    VisitedPool& operator=(VisitedPool&&) noexcept { return *this; }

    std::unique_ptr<VisitedList> acquire() {
        std::lock_guard<std::mutex> lock(mu_);
        if (free_.empty()) return std::make_unique<VisitedList>();
        auto v = std::move(free_.back());
        free_.pop_back();
        return v;
    }
    void release(std::unique_ptr<VisitedList> v) {
        std::lock_guard<std::mutex> lock(mu_);
        free_.push_back(std::move(v));
    }

private:
    std::mutex mu_;
    std::vector<std::unique_ptr<VisitedList>> free_;
};

} // namespace detail

class Index {
public:
    using dist_id = std::pair<float, std::uint32_t>; // (distance, internal id)

    Index(Space space, std::size_t dim, std::size_t max_elements = 0,
          std::size_t M = 16, std::size_t ef_construction = 200,
          std::uint64_t seed = 100)
        : space_(space), dim_(dim), M_(M), Mmax_(M), Mmax0_(2 * M),
          ef_construction_(std::max(ef_construction, M)),
          level_mult_(1.0 / std::log(static_cast<double>(M))),
          rng_(seed), seed_(seed) {
        if (dim_ == 0) throw std::invalid_argument("dim must be > 0");
        if (M_ < 2) throw std::invalid_argument("M must be >= 2");
        dist_ = (space_ == Space::L2) ? &l2_sq : &ip_distance;
        reserve(max_elements);
    }

    void reserve(std::size_t n) {
        data_.reserve(n * dim_);
        labels_.reserve(n);
        levels_.reserve(n);
        links0_.reserve(n * stride0());
        upper_.reserve(n);
    }

    std::size_t size() const { return labels_.size(); }
    std::size_t dim() const { return dim_; }
    Space space() const { return space_; }
    std::size_t M() const { return M_; }
    std::size_t ef_construction() const { return ef_construction_; }
    int max_level() const { return max_level_; }

    // Insert one vector. `vec` must hold dim() floats. Returns internal id.
    std::uint32_t add(const float* vec, std::uint64_t label) {
        const auto id = static_cast<std::uint32_t>(size());
        if (id == UINT32_MAX) throw std::length_error("index is full");

        data_.insert(data_.end(), vec, vec + dim_);
        if (space_ == Space::Cosine) normalize(&data_[std::size_t(id) * dim_]);
        labels_.push_back(label);

        const int level = sample_level();
        levels_.push_back(level);
        links0_.insert(links0_.end(), stride0(), 0);
        upper_.emplace_back(level > 0
            ? std::make_unique<std::uint32_t[]>(std::size_t(level) * strideU())
            : nullptr);
        if (level > 0)
            std::memset(upper_[id].get(), 0,
                        std::size_t(level) * strideU() * sizeof(std::uint32_t));

        if (id == 0) {                       // first element becomes the entry point
            entry_ = 0;
            max_level_ = level;
            return id;
        }

        const float* q = vector(id);
        std::uint32_t ep = entry_;

        // Greedy descent through layers above the new node's level.
        for (int l = max_level_; l > level; --l) ep = greedy_closest(q, ep, l);

        // Insert into each layer from min(level, max_level_) down to 0.
        auto visited = visited_pool_.acquire();
        for (int l = std::min(level, max_level_); l >= 0; --l) {
            auto candidates = search_layer(q, ep, ef_construction_, l, *visited);
            ep = connect(id, candidates, l);
        }
        visited_pool_.release(std::move(visited));

        if (level > max_level_) {
            max_level_ = level;
            entry_ = id;
        }
        return id;
    }

    // k-NN search. Returns up to k (distance, label) pairs, nearest first.
    std::vector<std::pair<float, std::uint64_t>>
    search(const float* query, std::size_t k, std::size_t ef) const {
        std::vector<std::pair<float, std::uint64_t>> out;
        if (size() == 0 || k == 0) return out;

        const float* q = query;
        std::vector<float> normed;
        if (space_ == Space::Cosine) {
            normed.assign(query, query + dim_);
            normalize(normed.data());
            q = normed.data();
        }

        std::uint32_t ep = entry_;
        for (int l = max_level_; l > 0; --l) ep = greedy_closest(q, ep, l);

        auto visited = visited_pool_.acquire();
        auto results = search_layer(q, ep, std::max(ef, k), 0, *visited);
        visited_pool_.release(std::move(visited));

        // results: max-heap ordered vector (heapified); sort ascending by distance.
        std::sort_heap(results.begin(), results.end());
        const std::size_t n = std::min(k, results.size());
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            out.emplace_back(results[i].first, labels_[results[i].second]);
        return out;
    }

    // ---- SQ8 fast lane -----------------------------------------------------

    // (Re)encode all stored vectors to int8 with a shared symmetric scale.
    // Cheap (one pass over the data); call again after further adds.
    void build_sq8() {
        codes_.resize(size() * dim_);
        qscale_ = sq8_encode(data_.data(), size(), dim_, codes_.data());
        codes_count_ = size();
    }

    bool sq8_ready() const { return size() > 0 && codes_count_ == size(); }

    // k-NN search that traverses the graph entirely in the integer domain
    // (4x less bandwidth per hop), then re-ranks the candidate pool with
    // exact float32 distances — returned distances are exact.
    std::vector<std::pair<float, std::uint64_t>>
    search_sq8(const float* query, std::size_t k, std::size_t ef) const {
        std::vector<std::pair<float, std::uint64_t>> out;
        if (size() == 0 || k == 0) return out;
        if (!sq8_ready())
            throw std::logic_error("SQ8 codes are stale: call build_sq8() after add()");

        const float* q = query;
        std::vector<float> normed;
        if (space_ == Space::Cosine) {
            normed.assign(query, query + dim_);
            normalize(normed.data());
            q = normed.data();
        }

        std::vector<std::int8_t> qcode(dim_);
        sq8_encode_query(q, dim_, qscale_, qcode.data());
        const std::int8_t* qc = qcode.data();
        // One global scale means raw integer distances order exactly like the
        // quantized metric, so no per-distance scaling is needed.
        const bool is_l2 = space_ == Space::L2;
        auto dist_to = [&](std::uint32_t id) -> std::int32_t {
            const std::int8_t* c = &codes_[std::size_t(id) * dim_];
            return is_l2 ? l2_sq_i8(qc, c, dim_) : -dot_i8(qc, c, dim_);
        };

        std::uint32_t ep = entry_;
        for (int l = max_level_; l > 0; --l) ep = greedy_closest_t(dist_to, ep, l);

        auto visited = visited_pool_.acquire();
        auto pool = search_layer_t(dist_to, ep, std::max(ef, k), 0, *visited);
        visited_pool_.release(std::move(visited));

        // Exact re-rank of the ef-sized pool with float32.
        std::vector<dist_id> exact;
        exact.reserve(pool.size());
        for (const auto& [di, id] : pool)
            exact.emplace_back(dist_(q, vector(id), dim_), id);
        std::sort(exact.begin(), exact.end());
        const std::size_t n = std::min(k, exact.size());
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i)
            out.emplace_back(exact[i].first, labels_[exact[i].second]);
        return out;
    }

    // ---- cache-aware relabeling --------------------------------------------

    // Renumber nodes in BFS order from the entry point over the layer-0 graph,
    // so neighbors that are traversed together sit close in memory. A pure
    // permutation: search results are identical before and after.
    void reorder() {
        const std::size_t n = size();
        if (n < 2) return;

        std::vector<std::uint32_t> order;            // old id, in new-id order
        order.reserve(n);
        std::vector<std::uint32_t> newid(n, UINT32_MAX);
        auto visit = [&](std::uint32_t v) {
            if (newid[v] == UINT32_MAX) {
                newid[v] = static_cast<std::uint32_t>(order.size());
                order.push_back(v);
            }
        };
        visit(entry_);
        for (std::size_t head = 0; head < order.size(); ++head) {
            const std::uint32_t* l = links(order[head], 0);
            for (std::uint32_t j = 1; j <= l[0]; ++j) visit(l[j]);
        }
        for (std::uint32_t v = 0; v < static_cast<std::uint32_t>(n); ++v)
            visit(v);                                // disconnected stragglers

        std::vector<float> data(n * dim_);
        std::vector<std::uint64_t> labels(n);
        std::vector<std::int32_t> levels(n);
        std::vector<std::uint32_t> links0(n * stride0());
        std::vector<std::unique_ptr<std::uint32_t[]>> upper(n);
        for (std::uint32_t ni = 0; ni < static_cast<std::uint32_t>(n); ++ni) {
            const std::uint32_t oi = order[ni];
            std::memcpy(&data[std::size_t(ni) * dim_], vector(oi),
                        dim_ * sizeof(float));
            labels[ni] = labels_[oi];
            levels[ni] = levels_[oi];
            const std::uint32_t* src = &links0_[std::size_t(oi) * stride0()];
            std::uint32_t* dst = &links0[std::size_t(ni) * stride0()];
            dst[0] = src[0];
            for (std::uint32_t j = 1; j <= src[0]; ++j) dst[j] = newid[src[j]];
            if (levels_[oi] > 0) {
                const std::size_t len = std::size_t(levels_[oi]) * strideU();
                upper[ni] = std::make_unique<std::uint32_t[]>(len);
                for (std::int32_t lev = 0; lev < levels_[oi]; ++lev) {
                    const std::uint32_t* s = upper_[oi].get() + std::size_t(lev) * strideU();
                    std::uint32_t* d = upper[ni].get() + std::size_t(lev) * strideU();
                    d[0] = s[0];
                    for (std::uint32_t j = 1; j <= s[0]; ++j) d[j] = newid[s[j]];
                }
            }
        }
        data_ = std::move(data);
        labels_ = std::move(labels);
        levels_ = std::move(levels);
        links0_ = std::move(links0);
        upper_ = std::move(upper);
        entry_ = newid[entry_];
        codes_count_ = std::numeric_limits<std::size_t>::max(); // codes stale
    }

    // ---- serialization -----------------------------------------------------

    void save(const std::string& path) const {
        std::ofstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open file for writing: " + path);
        const char magic[8] = {'H','N','S','W','L','I','T','E'};
        f.write(magic, 8);
        write_pod<std::uint32_t>(f, 1);                       // format version
        write_pod<std::uint8_t>(f, static_cast<std::uint8_t>(space_));
        write_pod<std::uint64_t>(f, dim_);
        write_pod<std::uint64_t>(f, M_);
        write_pod<std::uint64_t>(f, ef_construction_);
        write_pod<std::uint64_t>(f, seed_);
        write_pod<std::uint64_t>(f, size());
        write_pod<std::uint32_t>(f, entry_);
        write_pod<std::int32_t>(f, max_level_);
        const auto n = size();
        f.write(reinterpret_cast<const char*>(labels_.data()), n * sizeof(std::uint64_t));
        f.write(reinterpret_cast<const char*>(levels_.data()), n * sizeof(std::int32_t));
        f.write(reinterpret_cast<const char*>(data_.data()), n * dim_ * sizeof(float));
        f.write(reinterpret_cast<const char*>(links0_.data()),
                n * stride0() * sizeof(std::uint32_t));
        for (std::size_t i = 0; i < n; ++i)
            if (levels_[i] > 0)
                f.write(reinterpret_cast<const char*>(upper_[i].get()),
                        std::size_t(levels_[i]) * strideU() * sizeof(std::uint32_t));
        if (!f) throw std::runtime_error("write failed: " + path);
    }

    static Index load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open file for reading: " + path);
        char magic[8];
        f.read(magic, 8);
        if (std::memcmp(magic, "HNSWLITE", 8) != 0)
            throw std::runtime_error("not an hnswlite index: " + path);
        if (read_pod<std::uint32_t>(f) != 1)
            throw std::runtime_error("unsupported index format version");
        const auto space = static_cast<Space>(read_pod<std::uint8_t>(f));
        const auto dim = static_cast<std::size_t>(read_pod<std::uint64_t>(f));
        const auto M = static_cast<std::size_t>(read_pod<std::uint64_t>(f));
        const auto efc = static_cast<std::size_t>(read_pod<std::uint64_t>(f));
        const auto seed = read_pod<std::uint64_t>(f);
        const auto n = static_cast<std::size_t>(read_pod<std::uint64_t>(f));

        Index idx(space, dim, n, M, efc, seed);
        idx.entry_ = read_pod<std::uint32_t>(f);
        idx.max_level_ = read_pod<std::int32_t>(f);
        idx.labels_.resize(n);
        idx.levels_.resize(n);
        idx.data_.resize(n * dim);
        idx.links0_.resize(n * idx.stride0());
        f.read(reinterpret_cast<char*>(idx.labels_.data()), n * sizeof(std::uint64_t));
        f.read(reinterpret_cast<char*>(idx.levels_.data()), n * sizeof(std::int32_t));
        f.read(reinterpret_cast<char*>(idx.data_.data()), n * dim * sizeof(float));
        f.read(reinterpret_cast<char*>(idx.links0_.data()),
               n * idx.stride0() * sizeof(std::uint32_t));
        idx.upper_.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (idx.levels_[i] > 0) {
                const std::size_t len = std::size_t(idx.levels_[i]) * idx.strideU();
                idx.upper_[i] = std::make_unique<std::uint32_t[]>(len);
                f.read(reinterpret_cast<char*>(idx.upper_[i].get()),
                       len * sizeof(std::uint32_t));
            }
        }
        if (!f) throw std::runtime_error("truncated index file: " + path);
        return idx;
    }

    Index(Index&&) = default;
    Index& operator=(Index&&) = default;
    Index(const Index&) = delete;
    Index& operator=(const Index&) = delete;

private:
    // Link storage: layer 0 lives in one flat array (hot path, cache friendly),
    // stride0() uint32s per node: [count, id0, id1, ...]. Upper layers are rare
    // (~1/M of nodes per level) and live in per-node heap blocks with the same
    // [count, ids...] cell layout, one cell per level.
    std::size_t stride0() const { return Mmax0_ + 1; }
    std::size_t strideU() const { return Mmax_ + 1; }

    const float* vector(std::uint32_t id) const { return &data_[std::size_t(id) * dim_]; }

    std::uint32_t* links(std::uint32_t id, int layer) {
        return layer == 0 ? &links0_[std::size_t(id) * stride0()]
                          : upper_[id].get() + std::size_t(layer - 1) * strideU();
    }
    const std::uint32_t* links(std::uint32_t id, int layer) const {
        return const_cast<Index*>(this)->links(id, layer);
    }

    int sample_level() {
        std::uniform_real_distribution<double> u(0.0, 1.0);
        double r = u(rng_);
        if (r <= 0.0) r = std::numeric_limits<double>::min();
        return static_cast<int>(-std::log(r) * level_mult_);
    }

    void normalize(float* v) const {
        float norm = std::sqrt(dot(v, v, dim_));
        if (norm > 0.f)
            for (std::size_t i = 0; i < dim_; ++i) v[i] /= norm;
    }

    // Greedy walk to the locally closest node on `layer` (ef = 1).
    // `dist_to` maps an internal id to its distance from the query; the same
    // traversal serves float32 and the int8 fast lane.
    template <typename DistFn>
    std::uint32_t greedy_closest_t(DistFn&& dist_to, std::uint32_t ep, int layer) const {
        std::uint32_t cur = ep;
        auto cur_dist = dist_to(cur);
        bool improved = true;
        while (improved) {
            improved = false;
            const std::uint32_t* l = links(cur, layer);
            const std::uint32_t count = l[0];
            for (std::uint32_t j = 1; j <= count; ++j) {
                const auto d = dist_to(l[j]);
                if (d < cur_dist) {
                    cur_dist = d;
                    cur = l[j];
                    improved = true;
                }
            }
        }
        return cur;
    }

    std::uint32_t greedy_closest(const float* q, std::uint32_t ep, int layer) const {
        return greedy_closest_t(
            [&](std::uint32_t id) { return dist_(q, vector(id), dim_); }, ep, layer);
    }

    // Beam search on one layer (Algorithm 2). Returns the ef nearest found,
    // as a max-heap-ordered vector (std::*_heap on (distance, id) pairs).
    template <typename DistFn>
    auto search_layer_t(DistFn&& dist_to, std::uint32_t ep, std::size_t ef,
                        int layer, detail::VisitedList& visited) const {
        using DistT = decltype(dist_to(std::uint32_t{0}));
        using Pair = std::pair<DistT, std::uint32_t>;
        visited.reset(size());

        // candidates: min-heap of nodes to expand; results: max-heap of best ef.
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> candidates;
        std::vector<Pair> results;
        results.reserve(ef + 1);

        const auto d0 = dist_to(ep);
        candidates.emplace(d0, ep);
        results.emplace_back(d0, ep);
        visited.test_and_set(ep);

        while (!candidates.empty()) {
            const auto [d, c] = candidates.top();
            if (d > results.front().first && results.size() >= ef) break;
            candidates.pop();

            const std::uint32_t* l = links(c, layer);
            const std::uint32_t count = l[0];
            for (std::uint32_t j = 1; j <= count; ++j) {
                const std::uint32_t e = l[j];
                if (visited.test_and_set(e)) continue;
                const auto de = dist_to(e);
                if (results.size() < ef || de < results.front().first) {
                    candidates.emplace(de, e);
                    results.emplace_back(de, e);
                    std::push_heap(results.begin(), results.end());
                    if (results.size() > ef) {
                        std::pop_heap(results.begin(), results.end());
                        results.pop_back();
                    }
                }
            }
        }
        return results;
    }

    std::vector<dist_id> search_layer(const float* q, std::uint32_t ep,
                                      std::size_t ef, int layer,
                                      detail::VisitedList& visited) const {
        return search_layer_t(
            [&](std::uint32_t id) { return dist_(q, vector(id), dim_); },
            ep, ef, layer, visited);
    }

    // Neighbor selection heuristic (Algorithm 4): scan candidates nearest-first,
    // keep one only if it is closer to the query point than to anything already
    // kept — this preserves edges in diverse directions instead of clustering.
    void select_neighbors(std::vector<dist_id>& candidates, std::size_t M) const {
        std::sort(candidates.begin(), candidates.end());
        if (candidates.size() <= M) return;
        std::vector<dist_id> selected;
        selected.reserve(M);
        for (const auto& [d, e] : candidates) {
            if (selected.size() >= M) break;
            bool keep = true;
            for (const auto& [ds, s] : selected) {
                if (dist_(vector(e), vector(s), dim_) < d) {
                    keep = false;
                    break;
                }
            }
            if (keep) selected.emplace_back(d, e);
        }
        candidates = std::move(selected);
    }

    // Wire `id` into `layer` given beam-search results. Returns nearest result
    // as the entry point for the layer below.
    std::uint32_t connect(std::uint32_t id, std::vector<dist_id> candidates, int layer) {
        const std::uint32_t nearest =
            std::min_element(candidates.begin(), candidates.end())->second;
        const std::size_t Mmax = layer == 0 ? Mmax0_ : Mmax_;

        select_neighbors(candidates, M_);

        std::uint32_t* l = links(id, layer);
        l[0] = static_cast<std::uint32_t>(candidates.size());
        for (std::size_t j = 0; j < candidates.size(); ++j)
            l[j + 1] = candidates[j].second;

        // Back-links, shrinking any neighbor list that overflows Mmax.
        for (const auto& [d, nb] : candidates) {
            std::uint32_t* ln = links(nb, layer);
            if (ln[0] < Mmax) {
                ln[++ln[0]] = id;
            } else {
                std::vector<dist_id> all;
                all.reserve(ln[0] + 1);
                all.emplace_back(d, id);
                const float* nb_vec = vector(nb);
                for (std::uint32_t j = 1; j <= ln[0]; ++j)
                    all.emplace_back(dist_(nb_vec, vector(ln[j]), dim_), ln[j]);
                select_neighbors(all, Mmax);
                ln[0] = static_cast<std::uint32_t>(all.size());
                for (std::size_t j = 0; j < all.size(); ++j)
                    ln[j + 1] = all[j].second;
            }
        }
        return nearest;
    }

    template <typename T>
    static void write_pod(std::ofstream& f, T v) {
        f.write(reinterpret_cast<const char*>(&v), sizeof(T));
    }
    template <typename T>
    static T read_pod(std::ifstream& f) {
        T v{};
        f.read(reinterpret_cast<char*>(&v), sizeof(T));
        return v;
    }

    Space space_;
    std::size_t dim_;
    std::size_t M_, Mmax_, Mmax0_;
    std::size_t ef_construction_;
    double level_mult_;
    float (*dist_)(const float*, const float*, std::size_t);

    std::vector<float> data_;                 // n * dim, row-major
    std::vector<std::int8_t> codes_;          // SQ8 fast lane (built on demand)
    float qscale_ = 1.f;
    std::size_t codes_count_ = SIZE_MAX;      // size() when codes were built
    std::vector<std::uint64_t> labels_;
    std::vector<std::int32_t> levels_;
    std::vector<std::uint32_t> links0_;       // n * (Mmax0+1)
    std::vector<std::unique_ptr<std::uint32_t[]>> upper_;

    std::uint32_t entry_ = 0;
    int max_level_ = -1;
    std::mt19937_64 rng_;
    std::uint64_t seed_;
    mutable detail::VisitedPool visited_pool_;
};

} // namespace hnswlite
