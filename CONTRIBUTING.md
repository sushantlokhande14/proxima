# Contributing to proxima

Thanks for your interest in proxima. Bug reports, benchmarks on new
hardware or datasets, and pull requests are all welcome.

## Development setup

proxima needs a C++17 compiler (MSVC, GCC, or Clang) and Python 3.9+.

```bash
git clone https://github.com/sushantlokhande14/proxima
cd proxima
pip install .          # builds the extension via scikit-build-core + CMake
```

## Running the tests

```bash
python -m pytest tests/          # Python tests: NumPy round-trips, recall, serialization
```

Native C++ tests, no Python required:

```bash
cmake -B build -DPROXIMA_BUILD_TESTS=ON -DPROXIMA_BUILD_PYTHON=OFF
cmake --build build --config Release
ctest --test-dir build -C Release
```

## Benchmarks

```bash
pip install .[bench]             # pulls in hnswlib + faiss-cpu for the comparison
python bench/bench.py            # recall/QPS sweep vs hnswlib + FAISS
```

Benchmarks are single-threaded and machine-dependent. When reporting
numbers, include your CPU, the dataset, and the index parameters
(`M`, `ef_construction`, `ef_search`) so results are reproducible.

## Pull requests

- Keep changes focused: one topic per PR.
- Add or update tests for any behavior change.
- Anything touching the int8 (SQ8) traversal or the float re-rank should
  include a recall/QPS before-and-after from `bench/bench.py` — accuracy
  there is measured, not obvious.
- Run both the Python and native test suites before opening the PR.

## Where help is most useful

See the **Limitations** section of the [README](README.md) for open
directions. The highest-impact next steps are concurrent inserts,
per-dimension SQ8 codes with a fused re-rank, and runtime SIMD/CPU
dispatch (AVX2 is currently selected at compile time).
