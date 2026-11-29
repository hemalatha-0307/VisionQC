"""Greedy coreset subsampling for PatchCore's memory bank. Syllabus: random
projection (Johnson-Lindenstrauss), greedy farthest-point (minimax) coreset
selection.
"""
from __future__ import annotations

import numpy as np


def _chunked_random_projection(features: np.ndarray, proj_dim: int, *, seed: int, chunk: int = 20_000) -> np.ndarray:
    """Dense Gaussian random projection, applied in chunks and written
    straight into a preallocated output buffer. sklearn's
    SparseRandomProjection was tried first and dropped: its sparse-dense
    matmul internally `.ravel()`s a full COPY of the (N, D) input for the C
    routine, so peak RAM briefly doubles the whole feature array — on a
    ~3GB-free machine that alone was enough to fail a 314MB allocation.
    This chunked dense version never holds more than one chunk extra.
    """
    rng = np.random.default_rng(seed)
    d = features.shape[1]
    r = (rng.standard_normal((d, proj_dim)).astype(np.float32)) / np.sqrt(proj_dim)
    out = np.empty((features.shape[0], proj_dim), dtype=np.float32)
    for start in range(0, features.shape[0], chunk):
        end = min(start + chunk, features.shape[0])
        out[start:end] = features[start:end] @ r
    return out


def greedy_coreset(features: np.ndarray, fraction: float, projection_dim: int, *, seed: int = 42) -> np.ndarray:
    """Select a `fraction` subset of `features` (N, D) that covers the full
    set well, via greedy farthest-point selection in a random-projected
    space (selection only — the returned features are the ORIGINAL,
    unprojected vectors, so distance scoring at inference stays faithful).

    The per-iteration distance update reuses one preallocated (N, proj_dim)
    buffer via numpy's `out=` — recomputing it fresh every iteration (as a
    naive `projected - projected[idx]`) briefly allocates and frees an
    array the size of the whole projected set thousands of times in a row,
    which is exactly the kind of churn that fragments/exhausts memory on a
    ~3GB-free machine.
    """
    n = features.shape[0]
    n_select = max(1, int(n * fraction))
    if n_select >= n:
        return features

    rng = np.random.default_rng(seed)
    proj_dim = min(projection_dim, features.shape[1])
    projected = _chunked_random_projection(features, proj_dim, seed=seed)

    start = int(rng.integers(0, n))
    selected = np.empty(n_select, dtype=np.int64)
    selected[0] = start

    diff_buf = np.empty_like(projected)
    min_dist = np.empty(n, dtype=np.float32)
    np.subtract(projected, projected[start], out=diff_buf)
    np.einsum("ij,ij->i", diff_buf, diff_buf, out=min_dist)
    min_dist[start] = -1.0

    for i in range(1, n_select):
        next_idx = int(np.argmax(min_dist))
        selected[i] = next_idx
        np.subtract(projected, projected[next_idx], out=diff_buf)
        new_dist = np.einsum("ij,ij->i", diff_buf, diff_buf)
        np.minimum(min_dist, new_dist, out=min_dist)
        min_dist[next_idx] = -1.0

    return features[selected]
