"""Spectral Fiedler neuron ordering (static W0 & dynamic gradient covariance) and permutation controls."""

from __future__ import annotations

import hashlib

import numpy as np
import torch
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


def _fiedler_permutation_from_affinity(adj_in: np.ndarray, knn: int = 32) -> np.ndarray:
    """Compute Fiedler-vector permutation from a non-negative symmetric affinity matrix."""
    n = int(adj_in.shape[0])
    if n <= 2:
        return np.arange(n, dtype=np.int64)

    adj = np.maximum(np.asarray(adj_in, dtype=np.float64), 0.0).copy()
    np.fill_diagonal(adj, 0.0)

    k = min(max(1, int(knn)), n - 1)
    if k < n - 1:
        top_idx = np.argpartition(adj, -k, axis=1)[:, -k:]
        knn_adj = np.zeros_like(adj)
        row_idx = np.arange(n)[:, None]
        knn_adj[row_idx, top_idx] = adj[row_idx, top_idx]
        adj = np.maximum(knn_adj, knn_adj.T)

    if n <= 2048:
        # Small uniform floor ensures connected graph so Fiedler eigenvalue > 0
        adj = adj + 1e-4
        np.fill_diagonal(adj, 0.0)
        deg = adj.sum(axis=1)
        inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        l_sym = np.eye(n, dtype=np.float64) - (inv_sqrt_deg[:, None] * adj) * inv_sqrt_deg[None, :]
        l_sym = 0.5 * (l_sym + l_sym.T)
        _, vecs = eigh(l_sym, subset_by_index=[0, 1])
        fiedler = vecs[:, 1]
    else:
        # Scalable sparse normalized-affinity solver for large LLM dimensions (e.g. 3584+)
        # Connect open sequential path with 1e-4 floor so sparse graph is strictly connected
        idx = np.arange(n - 1)
        adj[idx, idx + 1] = np.maximum(adj[idx, idx + 1], 1e-4)
        adj[idx + 1, idx] = np.maximum(adj[idx + 1, idx], 1e-4)
        deg = adj.sum(axis=1)
        inv_sqrt_deg = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
        s_norm = csr_matrix((inv_sqrt_deg[:, None] * adj) * inv_sqrt_deg[None, :])
        # Top-2 algebraic eigenvalues of D^{-1/2} A D^{-1/2} == bottom-2 of I - D^{-1/2} A D^{-1/2}
        rng_v0 = np.linspace(-1.0, 1.0, n, dtype=np.float64)
        try:
            vals, vecs = eigsh(s_norm, k=2, which="LA", v0=rng_v0, tol=1e-7, maxiter=2000)
            order_ev = np.argsort(vals)[::-1]
            fiedler = vecs[:, order_ev[1]]
        except ArpackNoConvergence:
            l_sym = np.eye(n, dtype=np.float64) - s_norm.toarray()
            l_sym = 0.5 * (l_sym + l_sym.T)
            _, vecs_d = eigh(l_sym, subset_by_index=[0, 1])
            fiedler = vecs_d[:, 1]

    anchor = int(np.argmax(np.abs(fiedler)))
    if fiedler[anchor] < 0.0:
        fiedler = -fiedler

    return np.argsort(fiedler, kind="mergesort").astype(np.int64)


def _fiedler_permutation_from_rows(mat: np.ndarray, knn: int = 32) -> np.ndarray:
    """Compute Fiedler-vector permutation of rows of `mat` from cosine-similarity k-NN graph."""
    n = mat.shape[0]
    if n <= 2:
        return np.arange(n, dtype=np.int64)

    x = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    x_norm = x / norms
    sim = x_norm @ x_norm.T
    return _fiedler_permutation_from_affinity(sim, knn=knn)


def compute_fiedler_ordering(
    weight: np.ndarray | torch.Tensor,
    knn: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute row and column Fiedler permutations `(pi_r, pi_c)` for weight matrix W0."""
    if isinstance(weight, torch.Tensor):
        w_t = weight.detach().cpu()
        w_np = w_t.double().numpy() if w_t.dtype == torch.float64 else w_t.float().numpy()
    else:
        w_np = np.asarray(weight, dtype=np.float64)
    if w_np.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w_np.shape}")

    pi_r = _fiedler_permutation_from_rows(w_np, knn=knn)
    pi_c = _fiedler_permutation_from_rows(w_np.T, knn=knn)
    return pi_r, pi_c


def compute_grad_covariance_ordering_from_cov(
    c_row: np.ndarray | torch.Tensor,
    c_col: np.ndarray | torch.Tensor,
    knn: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Fiedler ordering `(pi_r, pi_c)` from task-gradient Gram/covariance matrices.

    Given `C_row = E[G G^T]` (`d_out x d_out`) and `C_col = E[G^T G]` (`d_in x d_in`),
    normalizes into absolute gradient correlation `|C_ij| / sqrt(C_ii * C_jj)` so both
    positively and negatively coupled task-active neurons are grouped together.
    """
    cr = (
        c_row.detach().cpu().float().numpy().astype(np.float64)
        if isinstance(c_row, torch.Tensor)
        else np.asarray(c_row, dtype=np.float64)
    )
    cc = (
        c_col.detach().cpu().float().numpy().astype(np.float64)
        if isinstance(c_col, torch.Tensor)
        else np.asarray(c_col, dtype=np.float64)
    )

    def _cov_to_corr(c_mat: np.ndarray) -> np.ndarray:
        diag = np.maximum(np.diag(c_mat), 1e-30)
        inv_std = 1.0 / np.sqrt(diag)
        corr = np.abs((inv_std[:, None] * c_mat) * inv_std[None, :])
        np.fill_diagonal(corr, 0.0)
        return np.clip(corr, 0.0, 1.0)

    pi_r = _fiedler_permutation_from_affinity(_cov_to_corr(cr), knn=knn)
    pi_c = _fiedler_permutation_from_affinity(_cov_to_corr(cc), knn=knn)
    return pi_r, pi_c


def invert_permutation(perm: np.ndarray) -> np.ndarray:
    """Return inverse permutation `inv` such that `inv[perm] == np.arange(len(perm))`."""
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def apply_ordering(arr: np.ndarray, pi_r: np.ndarray, pi_c: np.ndarray) -> np.ndarray:
    """Reorder 2D array into spectrally ordered coordinates `(pi_r, pi_c)`."""
    return arr[np.ix_(pi_r, pi_c)]


def unapply_ordering(arr: np.ndarray, pi_r: np.ndarray, pi_c: np.ndarray) -> np.ndarray:
    """Map a 2D array from ordered coordinates back onto native coordinates."""
    inv_r = invert_permutation(pi_r)
    inv_c = invert_permutation(pi_c)
    return arr[np.ix_(inv_r, inv_c)]


def random_permutation_pair(rows: int, cols: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample independent uniform random row and column permutations."""
    rng = np.random.default_rng(seed)
    return rng.permutation(rows).astype(np.int64), rng.permutation(cols).astype(np.int64)


class OrderedAxisCache:
    """In-memory cache of Fiedler orderings keyed by (layer_name, shape, content_hash)."""

    def __init__(self, knn: int = 32) -> None:
        self.knn = int(knn)
        self._cache: dict[tuple[str, tuple[int, int], str], tuple[np.ndarray, np.ndarray]] = {}

    @staticmethod
    def _tensor_digest(weight: np.ndarray | torch.Tensor) -> tuple[tuple[int, int], str]:
        if isinstance(weight, torch.Tensor):
            arr = weight.detach().cpu().float().numpy()
        else:
            arr = np.asarray(weight)
        h = hashlib.blake2b(
            f"{arr.dtype.str}:".encode() + np.ascontiguousarray(arr).tobytes(),
            digest_size=16,
        ).hexdigest()
        return (int(arr.shape[0]), int(arr.shape[1])), h

    def get(self, name: str, weight: np.ndarray | torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        shape, digest = self._tensor_digest(weight)
        key = (name, shape, digest)
        if key not in self._cache:
            self._cache[key] = compute_fiedler_ordering(weight, knn=self.knn)
        return self._cache[key]
