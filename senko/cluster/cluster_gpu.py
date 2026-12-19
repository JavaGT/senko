# https://github.com/modelscope/3D-Speaker/blob/main/speakerlab/process/cluster.py

# Copyright 3D-Speaker (https://github.com/alibaba-damo-academy/3D-Speaker). All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0)

from cuml.accel import install
install()

import numpy as np

# Sparse spectral helpers live in cluster_cpu (single owner); the GPU
# path reuses them and only the dense fallback differs (cuML-accel
# may intercept the dense eigensolve/KMeans on CUDA).
from .cluster_cpu import _SPARSE_SPECTRAL_MIN_N, _num_spks_from_lambdas, _sparse_spectral_embs

def _label_centers(x, labels):
    uniq, inverse = np.unique(labels, return_inverse=True)
    inverse = inverse.reshape(-1)
    counts = np.bincount(inverse, minlength=len(uniq)).astype(np.float64)
    sums = np.empty((len(uniq), x.shape[1]), dtype=np.float64)
    for j in range(x.shape[1]):
        sums[:, j] = np.bincount(inverse, weights=x[:, j], minlength=len(uniq))
    return uniq, sums / counts[:, None]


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
            random_state=42
        ).fit_transform(X)
        labels = hdbscan.HDBSCAN(min_samples=self.min_samples, min_cluster_size=self.min_cluster_size).fit_predict(umap_X)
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
            # Graph community detection is sequential CPU work even on the
            # GPU path (see GPU-CLUSTERING-RESEARCH.md); reuse the CPU
            # implementation rather than duplicating it here.
            from .cluster_cpu import LeidenCluster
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
