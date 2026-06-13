"""hnswlite: HNSW approximate nearest neighbor search, from scratch in modern C++."""

from hnswlite._core import Index, load, simd_enabled

__version__ = "0.1.0"
__all__ = ["Index", "load", "simd_enabled", "__version__"]
