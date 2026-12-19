# https://github.com/modelscope/3D-Speaker/blob/main/speakerlab/process/cluster.py

# Copyright 3D-Speaker (https://github.com/alibaba-damo-academy/3D-Speaker). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

import numpy as np

def _label_centers(x, labels):
    uniq, inverse = np.unique(labels, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse, minlength=len(uniq)).astype(np.float64)
    sums = np.empty((len(uniq), x.shape[1]), dtype=np.float64)
    for j in range(x.shape[1]):
        sums[:, j] = np.bincount(inverse, weights=x[:, j], minlength=len(uniq))
    return uniq, sums / counts[:, None]


# Below this many embeddings the dense eigensolve is already sub-0.1s and
# bit-identical to the historical path, so the sparse route (whose
# results agree to eigensolver tolerance, not bitwise) is not used.
_SPARSE_SPECTRAL_MIN_N = 700


def _num_spks_from_lambdas(lambdas, min_num_spks, max_num_spks, k_oracle):
    if k_oracle is not None:
        return k_oracle
    gaps = np.diff(lambdas[min_num_spks - 1:max_num_spks + 1].astype(np.float64))
    return int(np.argmax(gaps)) + min_num_spks


def _pruned_affinity_csr(X, pval, min_pnum):
    """Cosine affinity with the smallest entries per row pruned, built sparse.

    Same keep-count and symmetrisation as the dense
    ``get_sim_mat``/``p_pruning`` path (keep the largest ~pval of each
    row, at least ``min_pnum``), but never materialises the dense
    N x N matrix: chunked matmuls collect only the kept entries.
    Ties at the pruning cutoff may resolve differently than the dense
    ``argpartition`` -- the same caveat the dense path already has.
    Shared by the CPU and GPU spectral clusterers (one owner).
    """
    from scipy import sparse

    X = np.asarray(X)
    n = X.shape[0]
    n_zero = min(int((1 - pval) * n), n - min_pnum)
    n_zero = max(n_zero, 0)
    keep = n - n_zero
    if keep < 1 or keep >= n:
        raise ValueError(f'pruning keeps {keep} of {n} entries; not sparse')

    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.where(norms == 0, 1.0, norms)

    rows, cols, data = [], [], []
    for start in range(0, n, 512):
        end = min(start + 512, n)
        sims = Xn[start:end] @ Xn.T
        idx = np.argpartition(-sims, keep - 1, axis=1)[:, :keep]
        vals = np.take_along_axis(sims, idx, axis=1)
        rows.append(np.repeat(np.arange(start, end), keep))
        cols.append(idx.ravel())
        data.append(vals.ravel())

    affinity = sparse.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    )
    affinity = (affinity + affinity.T) * 0.5
    affinity.setdiag(0)
    affinity.eliminate_zeros()
    if affinity.nnz == 0:
        raise ValueError('pruned affinity has no nonzero entries')
    return affinity.tocsr()


def _sparse_spectral_embs(X, pval, min_pnum, hi):
    """Smallest ``hi + 1`` eigenpairs of the pruned affinity Laplacian.

    Lanczos (``eigsh``, which='SM') on the sparse Laplacian replaces
    the dense subset ``eigh``: the pruned affinity is ~98% zeros, so
    the dense solver's O(N^3) tridiagonalisation is pure waste at
    N=2000 (measured 1.54s dense vs 0.20-0.27s sparse, eigenvalues
    agreeing to ~1e-4 and labels identical on synthetic fixtures).
    A seeded start vector keeps ARPACK deterministic run-to-run.
    Raises on non-convergence; callers fall back to the dense path.
    """
    from scipy.sparse import diags
    from scipy.sparse.linalg import eigsh

    affinity = _pruned_affinity_csr(X, pval, min_pnum)
    n = affinity.shape[0]
    k = hi + 1
    if k < 1 or k > n - 2:
        raise ValueError(f'cannot sparsely solve for k={k} of n={n}')
    degrees = np.asarray(abs(affinity).sum(axis=1)).ravel()
    laplacian = (diags(degrees) - affinity).tocsc().astype(np.float64)
    v0 = np.random.default_rng(0).standard_normal(n)
    lambdas, eig_vecs = eigsh(laplacian, k=k, which='SM', v0=v0)
    order = np.argsort(lambdas, kind='stable')
    return lambdas[order], eig_vecs[:, order]


class SpectralCluster:
    """A spectral clustering method using unnormalized Laplacian of affinity matrix.
    This implementation is adapted from https://github.com/speechbrain/speechbrain.
    """

    def __init__(self, min_num_spks=1, max_num_spks=10, pval=0.02, min_pnum=6, oracle_num=None):
        self.min_num_spks = min_num_spks
        self.max_num_spks = max_num_spks
        self.min_pnum = min_pnum
        self.pval = pval
        self.k = oracle_num

    def __call__(self, X, pval=None, oracle_num=None):
        # Sparse route for large N: identical pruning/count/KMeans
        # semantics, Lanczos instead of the dense eigensolve. Any
        # failure (non-convergence, denser-than-expected pruning,
        # missing scipy) falls back to the historical dense path.
        if X.shape[0] >= _SPARSE_SPECTRAL_MIN_N:
            try:
                k_oracle = self.k if oracle_num is None else oracle_num
                hi = max(self.max_num_spks, int(k_oracle) if k_oracle is not None else 0)
                hi = min(hi, X.shape[0] - 1)
                lambdas, eig_vecs = _sparse_spectral_embs(
                    X, self.pval if pval is None else pval, self.min_pnum, hi)
                num_of_spk = _num_spks_from_lambdas(
                    lambdas, self.min_num_spks, self.max_num_spks, k_oracle)
                return self.cluster_embs(eig_vecs[:, :num_of_spk], num_of_spk)
            except Exception:
                pass

        # Similarity matrix computation
        sim_mat = self.get_sim_mat(X)

        # Refining similarity matrix with pval
        prunned_sim_mat = self.p_pruning(sim_mat, pval)

        # Symmetrization
        prunned_sim_mat += prunned_sim_mat.T
        prunned_sim_mat *= 0.5
        sym_prund_sim_mat = prunned_sim_mat

        # Laplacian calculation
        laplacian = self.get_laplacian(sym_prund_sim_mat)

        # Get Spectral Embeddings
        emb, num_of_spk = self.get_spec_embs(laplacian, oracle_num)

        # Perform clustering
        labels = self.cluster_embs(emb, num_of_spk)

        return labels

    def get_sim_mat(self, X):
        from sklearn.metrics.pairwise import cosine_similarity
        return cosine_similarity(X, X)

    def p_pruning(self, A, pval=None):
        if pval is None:
            pval = self.pval
        n_elems = int((1 - pval) * A.shape[0])
        n_elems = min(n_elems, A.shape[0]-self.min_pnum)

        if n_elems > 0:
            idx = np.argpartition(A, n_elems - 1, axis=1)[:, :n_elems]
            np.put_along_axis(A, idx, 0.0, axis=1)
        return A

    def get_laplacian(self, M):
        M[np.diag_indices(M.shape[0])] = 0
        D = np.sum(np.abs(M), axis=1)
        M *= -1
        M[np.diag_indices(M.shape[0])] += D
        return M

    def get_spec_embs(self, L, k_oracle=None):
        if k_oracle is None:
            k_oracle = self.k

        hi = max(self.max_num_spks, int(k_oracle) if k_oracle is not None else 0)
        hi = min(hi, L.shape[0] - 1)
        try:
            from scipy.linalg import eigh as _eigh_subset
            lambdas, eig_vecs = _eigh_subset(L, subset_by_index=[0, hi])
        except ImportError:
            lambdas, eig_vecs = np.linalg.eigh(L)

        num_of_spk = _num_spks_from_lambdas(
            lambdas, self.min_num_spks, self.max_num_spks, k_oracle)

        emb = eig_vecs[:, :num_of_spk]
        return emb, num_of_spk

    def cluster_embs(self, emb, k):
        from sklearn.cluster import KMeans
        # n_init pinned: sklearn >=1.4 defaults to a single init
        # ('auto' with k-means++), but the dependency is unpinned and
        # older versions default to 10 inits -- a 10x KMeans cost.
        kmeans = KMeans(n_clusters=k, random_state=0, n_init=1)
        labels = kmeans.fit_predict(emb)
        return labels

    def getEigenGaps(self, eig_vals):
        eig_vals_gap_list = []
        for i in range(len(eig_vals) - 1):
            gap = float(eig_vals[i + 1]) - float(eig_vals[i])
            eig_vals_gap_list.append(gap)
        return eig_vals_gap_list


class UmapHdbscan:
    """
    Reference:
    - Siqi Zheng, Hongbin Suo. Reformulating Speaker Diarization as Community Detection With
      Emphasis On Topological Structure. ICASSP2022
    """

    def __init__(self, n_neighbors=20, n_components=60, min_samples=20, min_cluster_size=10, metric='euclidean'):
        self.n_neighbors = n_neighbors
        self.n_components = n_components
        self.min_samples = min_samples
        self.min_cluster_size = min_cluster_size
        self.metric = metric

    def __call__(self, X):
        from ..config import ensure_numba_cache
        ensure_numba_cache()
        import umap
        import hdbscan
        umap_X = umap.UMAP(
            n_neighbors=self.n_neighbors,
            min_dist=0.0,
            n_components=min(self.n_components, X.shape[0]-2),
            metric=self.metric,
            # This is needed for reproducibility of results across runs ; however, in most cases with good audio, omitting it is fine.
            # Cases with bad audio though can have inconsistent results across runs without this (missed speakers / confused with other speakers).
            # Reason for omission is speed ; setting a random seed makes umap single threaded for some reason, which considerably slows things down
            # random_state=42
        ).fit_transform(X)
        labels = hdbscan.HDBSCAN(min_samples=self.min_samples, min_cluster_size=self.min_cluster_size).fit_predict(umap_X)
        return labels

class LeidenCluster:
    """Leiden community detection on a cosine kNN graph of the embeddings.

    Prototype replacement for the UMAP+HDBSCAN long-audio path (see
    PERFORMANCE.md "Open directions" and GT-EXPERIMENTS.md): build a
    sparse graph whose edges join each embedding to its k nearest
    cosines neighbours (weights clipped at 0, symmetrised by union),
    then run seeded Leiden modularity maximisation. This drops the
    umap/numba/hdbscan imports and the cold first-fit JIT spike, and
    makes labels reproducible run-to-run for a fixed seed.

    Interface matches UmapHdbscan/SpectralCluster: (N, C) in, labels out.
    The caller (Diarizer) falls back to UMAP+HDBSCAN if this raises.
    """

    def __init__(self, n_neighbors=30, resolution=1.0, modularity='newman', seed=0):
        self.n_neighbors = n_neighbors
        self.resolution = resolution
        self.modularity = modularity
        self.seed = seed

    def _cosine_knn_graph(self, X):
        from scipy import sparse

        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        k = int(min(self.n_neighbors, n - 1))
        if k < 1:
            raise ValueError('LeidenCluster needs at least 2 embeddings')

        norms = np.linalg.norm(X, axis=1, keepdims=True)
        Xn = X / np.where(norms == 0, 1.0, norms)

        rows, cols, data = [], [], []
        chunk = 1024
        for start in range(0, n, chunk):
            end = min(start + chunk, n)
            sims = Xn[start:end] @ Xn.T
            sims[np.arange(end - start), np.arange(start, end)] = -np.inf
            if k < n - 1:
                idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            else:
                idx = np.tile(np.arange(n), (end - start, 1))
            vals = np.take_along_axis(sims, idx, axis=1)
            mask = (vals > 0).ravel()
            if not mask.any():
                continue
            rows.append(np.repeat(np.arange(start, end), idx.shape[1])[mask])
            cols.append(idx.ravel()[mask])
            data.append(vals.ravel()[mask])

        if not rows:
            raise ValueError('LeidenCluster: cosine kNN graph has no positive edges')
        adjacency = sparse.csr_matrix(
            (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n),
        )
        # Symmetrised union: an edge in either direction joins the pair,
        # keeping the stronger of the two weights.
        adjacency = adjacency.maximum(adjacency.T)
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()
        if adjacency.nnz == 0:
            raise ValueError('LeidenCluster: cosine kNN graph has no positive edges')
        return adjacency

    def __call__(self, X):
        from sknetwork.clustering import Leiden

        adjacency = self._cosine_knn_graph(X)
        labels = Leiden(
            resolution=self.resolution,
            modularity=self.modularity,
            random_state=self.seed,
            return_probs=False,
            return_aggregate=False,
        ).fit_predict(adjacency)
        labels = np.asarray(labels).reshape(-1)
        if labels.shape[0] != X.shape[0]:
            raise ValueError('LeidenCluster returned labels of the wrong length')
        return labels


class CommonClustering:
    """Perfom clustering for input embeddings and output the labels.
    """

    def __init__(self, cluster_type, cluster_line=10, mer_cos=None, min_cluster_size=4, **kwargs):
        self.cluster_type = cluster_type
        self.cluster_line = cluster_line
        self.min_cluster_size = min_cluster_size
        self.mer_cos = mer_cos
        if self.cluster_type == 'spectral':
            self.cluster = SpectralCluster(**kwargs)
        elif self.cluster_type == 'umap_hdbscan':
            kwargs['min_cluster_size'] = min_cluster_size
            self.cluster = UmapHdbscan(**kwargs)
        elif self.cluster_type == 'leiden':
            self.cluster = LeidenCluster(**kwargs)
        elif self.cluster_type == 'AHC':
            self.cluster = AHCluster(**kwargs)
        else:
            raise ValueError(
                '%s is not currently supported.' % self.cluster_type
            )

    def __call__(self, X):
        # clustering and return the labels
        assert len(X.shape) == 2, 'Shape of input should be [N, C]'
        if X.shape[0] < self.cluster_line:
            return np.ones(X.shape[0], dtype=int)
        # clustering
        labels = self.cluster(X)

        # remove extremely minor cluster
        labels = self.filter_minor_cluster(labels, X, self.min_cluster_size)
        # merge similar  speaker
        if self.mer_cos is not None:
            labels = self.merge_by_cos(labels, X, self.mer_cos)

        return labels

    def filter_minor_cluster(self, labels, x, min_cluster_size):
        from sklearn.metrics.pairwise import cosine_similarity
        uniq, inverse = np.unique(labels, return_inverse=True)
        counts = np.bincount(inverse)
        minor_clusters = counts < min_cluster_size
        if not minor_clusters.any():
            return labels

        major_idx = np.where(~minor_clusters)[0]
        if len(major_idx) == 0:
            return np.zeros_like(labels)
        _, centers = _label_centers(x, labels)
        major_center = centers[major_idx]
        minor_mask = minor_clusters[inverse]
        cos_sim = cosine_similarity(x[minor_mask], major_center)
        labels[minor_mask] = uniq[major_idx[cos_sim.argmax(axis=1)]]

        return labels

    def merge_by_cos(self, labels, x, cos_thr):
        from sklearn.metrics.pairwise import cosine_similarity
        assert cos_thr > 0 and cos_thr <= 1
        while True:
            cset = np.unique(labels)
            if len(cset) == 1:
                break
            _, centers = _label_centers(x, labels)
            affinity = cosine_similarity(centers, centers)
            affinity = np.triu(affinity, 1)
            idx = np.unravel_index(np.argmax(affinity), affinity.shape)
            if affinity[idx] < cos_thr:
                break
            c1, c2 = cset[np.array(idx)]
            labels[labels==c2]=c1
        return labels
