// hnswlite — pybind11 bindings.
// numpy in/out, GIL released during builds and searches, optional
// multi-threaded batch queries (reads are safe once writes stop).
#include <hnswlite/hnsw.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <atomic>
#include <exception>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;
using farray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using larray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

namespace {

hnswlite::Space parse_space(const std::string& s) {
    if (s == "l2") return hnswlite::Space::L2;
    if (s == "ip") return hnswlite::Space::IP;
    if (s == "cosine") return hnswlite::Space::Cosine;
    throw py::value_error("space must be 'l2', 'ip' or 'cosine', got '" + s + "'");
}

const char* space_name(hnswlite::Space s) {
    switch (s) {
        case hnswlite::Space::L2: return "l2";
        case hnswlite::Space::IP: return "ip";
        default: return "cosine";
    }
}

// Accept (n, dim) or a single (dim,) vector; returns (pointer, rows).
std::pair<const float*, std::size_t> check_2d(const farray& a, std::size_t dim,
                                              const char* what) {
    if (a.ndim() == 1) {
        if (static_cast<std::size_t>(a.shape(0)) != dim)
            throw py::value_error(std::string(what) + ": expected " +
                                  std::to_string(dim) + " dims, got " +
                                  std::to_string(a.shape(0)));
        return {a.data(), 1};
    }
    if (a.ndim() != 2 || static_cast<std::size_t>(a.shape(1)) != dim)
        throw py::value_error(std::string(what) + ": expected shape (n, " +
                              std::to_string(dim) + ")");
    return {a.data(), static_cast<std::size_t>(a.shape(0))};
}

class PyIndex {
public:
    PyIndex(std::size_t dim, const std::string& space, std::size_t M,
            std::size_t ef_construction, std::size_t max_elements,
            std::uint64_t seed)
        : idx_(parse_space(space), dim, max_elements, M, ef_construction, seed) {}

    explicit PyIndex(hnswlite::Index&& idx) : idx_(std::move(idx)) {}

    void add(const farray& vectors, py::object labels_obj) {
        auto [data, n] = check_2d(vectors, idx_.dim(), "vectors");

        std::vector<std::uint64_t> labels(n);
        if (labels_obj.is_none()) {
            for (std::size_t i = 0; i < n; ++i)
                labels[i] = idx_.size() + i;
        } else {
            larray la = labels_obj.cast<larray>();
            if (la.ndim() != 1 || static_cast<std::size_t>(la.shape(0)) != n)
                throw py::value_error("labels must be a 1-D array with one entry per vector");
            for (std::size_t i = 0; i < n; ++i)
                labels[i] = static_cast<std::uint64_t>(la.data()[i]);
        }

        py::gil_scoped_release release;
        for (std::size_t i = 0; i < n; ++i)
            idx_.add(data + i * idx_.dim(), labels[i]);
    }

    py::tuple search(const farray& queries, std::size_t k, py::object ef_obj,
                     int num_threads, const std::string& mode) {
        auto [data, m] = check_2d(queries, idx_.dim(), "queries");
        const std::size_t ef = ef_obj.is_none() ? ef_ : ef_obj.cast<std::size_t>();

        bool sq8 = false;
        if (mode == "sq8") {
            sq8 = true;
            if (!idx_.sq8_ready()) {
                py::gil_scoped_release release;
                idx_.build_sq8();           // lazy (re)encode after adds
            }
        } else if (mode != "float") {
            throw py::value_error("mode must be 'float' or 'sq8', got '" + mode + "'");
        }

        larray labels({m, k});
        farray dists({m, k});
        auto* lab = labels.mutable_data();
        auto* dst = dists.mutable_data();

        unsigned threads = num_threads > 0
            ? static_cast<unsigned>(num_threads)
            : std::max(1u, std::thread::hardware_concurrency());
        threads = static_cast<unsigned>(std::min<std::size_t>(threads, m ? m : 1));

        auto run = [&](std::size_t qi) {
            auto res = sq8 ? idx_.search_sq8(data + qi * idx_.dim(), k, ef)
                           : idx_.search(data + qi * idx_.dim(), k, ef);
            for (std::size_t j = 0; j < k; ++j) {
                if (j < res.size()) {
                    lab[qi * k + j] = static_cast<std::int64_t>(res[j].second);
                    dst[qi * k + j] = res[j].first;
                } else {
                    lab[qi * k + j] = -1;
                    dst[qi * k + j] = std::numeric_limits<float>::infinity();
                }
            }
        };

        {
            py::gil_scoped_release release;
            if (threads <= 1) {
                for (std::size_t qi = 0; qi < m; ++qi) run(qi);
            } else {
                std::atomic<std::size_t> next{0};
                std::exception_ptr err;
                std::mutex err_mu;
                std::vector<std::thread> pool;
                pool.reserve(threads);
                for (unsigned t = 0; t < threads; ++t) {
                    pool.emplace_back([&] {
                        try {
                            for (std::size_t qi = next++; qi < m; qi = next++) run(qi);
                        } catch (...) {
                            std::lock_guard<std::mutex> lock(err_mu);
                            if (!err) err = std::current_exception();
                        }
                    });
                }
                for (auto& th : pool) th.join();
                if (err) std::rethrow_exception(err);
            }
        }
        return py::make_tuple(labels, dists);
    }

    void save(const std::string& path) const {
        py::gil_scoped_release release;
        idx_.save(path);
    }

    void reorder() {
        py::gil_scoped_release release;
        idx_.reorder();
    }

    const hnswlite::Index& raw() const { return idx_; }

    std::size_t ef_ = 50; // default search beam width

private:
    hnswlite::Index idx_;
};

} // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "hnswlite: HNSW approximate nearest neighbor search, from scratch in C++";

    py::class_<PyIndex>(m, "Index")
        .def(py::init<std::size_t, const std::string&, std::size_t, std::size_t,
                      std::size_t, std::uint64_t>(),
             py::arg("dim"), py::arg("space") = "l2", py::arg("M") = 16,
             py::arg("ef_construction") = 200, py::arg("max_elements") = 0,
             py::arg("seed") = 100,
             "Create an empty index. space: 'l2', 'ip' or 'cosine'.")
        .def("add", &PyIndex::add, py::arg("vectors"), py::arg("labels") = py::none(),
             "Insert float32 vectors of shape (n, dim). labels defaults to "
             "sequential ids starting at the current size.")
        .def("search", &PyIndex::search, py::arg("queries"), py::arg("k") = 10,
             py::arg("ef") = py::none(), py::arg("num_threads") = 1,
             py::arg("mode") = "float",
             "k-NN query. Returns (labels (m,k) int64, distances (m,k) float32); "
             "missing results are padded with -1 / inf. ef defaults to index.ef; "
             "num_threads<=0 uses all cores. mode='sq8' traverses the graph in "
             "the integer domain (4x less bandwidth) and re-ranks the candidate "
             "pool with exact float32 distances.")
        .def("reorder", &PyIndex::reorder,
             "Relabel nodes in BFS order from the entry point for cache "
             "locality. Pure permutation: results are unchanged, queries get "
             "faster.")
        .def("save", &PyIndex::save, py::arg("path"))
        .def_readwrite("ef", &PyIndex::ef_, "Default search beam width.")
        .def("__len__", [](const PyIndex& s) { return s.raw().size(); })
        .def_property_readonly("dim", [](const PyIndex& s) { return s.raw().dim(); })
        .def_property_readonly("space",
                               [](const PyIndex& s) { return space_name(s.raw().space()); })
        .def_property_readonly("M", [](const PyIndex& s) { return s.raw().M(); })
        .def_property_readonly("ef_construction",
                               [](const PyIndex& s) { return s.raw().ef_construction(); })
        .def_property_readonly("max_level",
                               [](const PyIndex& s) { return s.raw().max_level(); })
        .def("__repr__", [](const PyIndex& s) {
            return "<hnswlite.Index space=" + std::string(space_name(s.raw().space())) +
                   " dim=" + std::to_string(s.raw().dim()) +
                   " size=" + std::to_string(s.raw().size()) +
                   " M=" + std::to_string(s.raw().M()) + ">";
        });

    m.def("load",
          [](const std::string& path) { return PyIndex(hnswlite::Index::load(path)); },
          py::arg("path"), "Load an index saved with Index.save().");
    m.def("simd_enabled", &hnswlite::simd_enabled,
          "True if the module was compiled with AVX2+FMA kernels.");
}
