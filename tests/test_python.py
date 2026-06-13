"""hnswlite Python binding tests: recall vs numpy brute force, all spaces,
save/load, input validation, threaded-search consistency."""

import numpy as np
import pytest

import hnswlite

RNG = np.random.default_rng(42)


def clustered(n, dim, n_centers=50, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 10, size=(n_centers, dim)).astype(np.float32)
    assign = rng.integers(0, n_centers, size=n)
    return (centers[assign] + rng.normal(0, 1, size=(n, dim))).astype(np.float32)


def brute_force_knn(data, queries, k, space):
    if space == "l2":
        d = ((queries[:, None, :] - data[None, :, :]) ** 2).sum(-1)
    else:
        x, q = data, queries
        if space == "cosine":
            x = x / np.linalg.norm(x, axis=1, keepdims=True)
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
        d = 1.0 - q @ x.T
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def recall(found, truth):
    hits = sum(len(set(f) & set(t)) for f, t in zip(found, truth))
    return hits / truth.size


@pytest.fixture(scope="module")
def l2_setup():
    data = clustered(5000, 32)
    queries = clustered(100, 32, seed=7)
    idx = hnswlite.Index(dim=32, space="l2", M=16, ef_construction=200, seed=42)
    idx.add(data)
    return idx, data, queries


@pytest.mark.parametrize("space", ["l2", "ip", "cosine"])
def test_recall_against_brute_force(space):
    data = clustered(3000, 24)
    queries = clustered(50, 24, seed=7)
    if space == "ip":
        # keep IP well-behaved: unit-norm data so larger dot = closer
        data = data / np.linalg.norm(data, axis=1, keepdims=True)
        queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    idx = hnswlite.Index(dim=24, space=space, M=16, ef_construction=200, seed=1)
    idx.add(data)
    labels, _ = idx.search(queries, k=10, ef=120)
    truth = brute_force_knn(data, queries, 10, space)
    assert recall(labels, truth) >= 0.9


def test_self_query_exact(l2_setup):
    idx, data, _ = l2_setup
    labels, dists = idx.search(data[:200], k=1, ef=100)
    assert (labels[:, 0] == np.arange(200)).mean() >= 0.99
    np.testing.assert_allclose(dists[labels[:, 0] == np.arange(200), 0], 0, atol=1e-3)


def test_custom_labels():
    data = clustered(500, 16)
    labels_in = np.arange(500, dtype=np.int64) * 7 + 3
    idx = hnswlite.Index(dim=16)
    idx.add(data, labels_in)
    found, _ = idx.search(data[:20], k=1, ef=50)
    assert (found[:, 0] == labels_in[:20]).all()


def test_distances_sorted_and_padding():
    idx = hnswlite.Index(dim=8)
    idx.add(clustered(5, 8))
    labels, dists = idx.search(clustered(3, 8, seed=1), k=10)
    assert labels.shape == (3, 10) and dists.shape == (3, 10)
    assert (labels[:, :5] >= 0).all() and (labels[:, 5:] == -1).all()
    assert np.isinf(dists[:, 5:]).all()
    for row in dists[:, :5]:
        assert (np.diff(row) >= 0).all()


def test_save_load_roundtrip(tmp_path, l2_setup):
    idx, _, queries = l2_setup
    path = str(tmp_path / "index.bin")
    idx.save(path)
    idx2 = hnswlite.load(path)
    assert len(idx2) == len(idx)
    assert (idx2.space, idx2.dim, idx2.M) == (idx.space, idx.dim, idx.M)
    l1, d1 = idx.search(queries, k=10, ef=100)
    l2, d2 = idx2.search(queries, k=10, ef=100)
    np.testing.assert_array_equal(l1, l2)
    np.testing.assert_array_equal(d1, d2)


def test_threaded_search_matches_single(l2_setup):
    idx, _, queries = l2_setup
    l1, d1 = idx.search(queries, k=10, ef=100, num_threads=1)
    l8, d8 = idx.search(queries, k=10, ef=100, num_threads=8)
    np.testing.assert_array_equal(l1, l8)
    np.testing.assert_array_equal(d1, d8)


def test_single_vector_inputs():
    idx = hnswlite.Index(dim=12)
    idx.add(RNG.random(12, dtype=np.float32))           # 1-D add
    idx.add(RNG.random((10, 12), dtype=np.float32))
    labels, dists = idx.search(RNG.random(12, dtype=np.float32), k=3)
    assert labels.shape == (1, 3)


def test_input_validation():
    idx = hnswlite.Index(dim=16)
    with pytest.raises(ValueError):
        idx.add(np.zeros((5, 8), dtype=np.float32))     # wrong dim
    idx.add(np.zeros((5, 16), dtype=np.float32))
    with pytest.raises(ValueError):
        idx.add(np.zeros((5, 16), dtype=np.float32), np.arange(3))  # label len
    with pytest.raises(ValueError):
        hnswlite.Index(dim=16, space="bogus")
    with pytest.raises(ValueError):
        hnswlite.Index(dim=0)


def test_empty_index_search():
    idx = hnswlite.Index(dim=4)
    labels, dists = idx.search(np.zeros((2, 4), dtype=np.float32), k=3)
    assert (labels == -1).all() and np.isinf(dists).all()


def test_sq8_recall_close_to_float(l2_setup):
    idx, data, queries = l2_setup
    truth = brute_force_knn(data, queries, 10, "l2")
    lf, _ = idx.search(queries, k=10, ef=120)
    ls, _ = idx.search(queries, k=10, ef=120, mode="sq8")
    assert recall(ls, truth) >= recall(lf, truth) - 0.05


def test_sq8_distances_are_exact(l2_setup):
    idx, data, queries = l2_setup
    labels, dists = idx.search(queries[:20], k=5, ef=100, mode="sq8")
    exact = ((queries[:20, None, :] - data[labels]) ** 2).sum(-1)
    np.testing.assert_allclose(dists, exact, rtol=1e-4, atol=1e-3)


def test_sq8_codes_rebuilt_after_add():
    idx = hnswlite.Index(dim=16)
    idx.add(clustered(200, 16))
    idx.search(clustered(5, 16, seed=1), k=3, mode="sq8")
    idx.add(clustered(50, 16, seed=2))          # codes now stale
    labels, _ = idx.search(clustered(5, 16, seed=1), k=3, mode="sq8")
    assert labels.shape == (5, 3)               # lazily re-encoded, no throw


def test_sq8_threaded_matches_single(l2_setup):
    idx, _, queries = l2_setup
    l1, d1 = idx.search(queries, k=10, ef=100, mode="sq8", num_threads=1)
    l8, d8 = idx.search(queries, k=10, ef=100, mode="sq8", num_threads=8)
    np.testing.assert_array_equal(l1, l8)
    np.testing.assert_array_equal(d1, d8)


def test_reorder_preserves_results():
    data = clustered(3000, 24)
    queries = clustered(50, 24, seed=7)
    idx = hnswlite.Index(dim=24, M=16, ef_construction=200, seed=1)
    idx.add(data)
    l1, d1 = idx.search(queries, k=10, ef=100)
    idx.reorder()
    l2_, d2 = idx.search(queries, k=10, ef=100)
    np.testing.assert_array_equal(l1, l2_)
    np.testing.assert_array_equal(d1, d2)
    # sq8 still works after reorder, and save/load keeps the new layout
    ls, _ = idx.search(queries, k=10, ef=100, mode="sq8")
    assert ls.shape == (50, 10)


def test_reorder_then_save_load(tmp_path):
    data = clustered(1000, 16)
    idx = hnswlite.Index(dim=16)
    idx.add(data)
    idx.reorder()
    l1, d1 = idx.search(data[:20], k=5, ef=80)
    path = str(tmp_path / "reordered.bin")
    idx.save(path)
    idx2 = hnswlite.load(path)
    l2_, d2 = idx2.search(data[:20], k=5, ef=80)
    np.testing.assert_array_equal(l1, l2_)
    np.testing.assert_array_equal(d1, d2)


def test_invalid_mode(l2_setup):
    idx, _, queries = l2_setup
    with pytest.raises(ValueError):
        idx.search(queries[:1], k=3, mode="int4")


def test_ef_property_default():
    idx = hnswlite.Index(dim=8)
    idx.add(clustered(100, 8))
    idx.ef = 64
    labels, _ = idx.search(clustered(5, 8, seed=3), k=5)  # uses idx.ef
    assert labels.shape == (5, 5)
