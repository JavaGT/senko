"""Tests for the sparse (Lanczos) spectral-clustering route.

The sparse path replaces the dense subset eigensolve for large N
(>= _SPARSE_SPECTRAL_MIN_N) with identical pruning / speaker-count /
KMeans semantics. These tests pin: label agreement with the dense
path on synthetic fixtures, determinism (seeded ARPACK start), the
small-N dense path, and the dense fallback when the sparse solver
fails. Synthetic clusters only prove plumbing/agreement; real-data
DER validation is still the promotion gate (see PERFORMANCE.md).

Run with: python -m unittest tests.test_spectral_clustering -v
Requires the package dependencies (numpy, scipy, scikit-learn,
pyyaml) and a dev build present, like importing senko itself.
"""

import unittest
from unittest import mock

import numpy as np
from sklearn.metrics import adjusted_rand_score

from senko.cluster import cluster_cpu
from senko.cluster.cluster_cpu import CommonClustering, SpectralCluster


def make_clusters(n=900, k=4, dim=192, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((k, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    y = rng.integers(0, k, n)
    noise = rng.standard_normal((n, dim))
    noise /= np.linalg.norm(noise, axis=1, keepdims=True)
    X = 2.5 * centers[y] + 0.8 * noise
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X.astype(np.float32), y


def spectral_args():
    # Mirrors senko/cluster/conf/spectral.yaml (minus mer_cos/minor
    # filtering is CommonClustering's, kept here as in production).
    return dict(cluster_type='spectral', mer_cos=0.875, min_num_spks=1,
                max_num_spks=15, min_cluster_size=4, oracle_num=None,
                pval=0.012)


class TestSparseSpectral(unittest.TestCase):
    def test_recovers_clusters_above_sparse_threshold(self):
        X, y = make_clusters(n=900)
        labels = CommonClustering(**spectral_args())(X)
        self.assertEqual(labels.shape[0], X.shape[0])
        self.assertGreater(adjusted_rand_score(y, labels), 0.95)

    def test_agrees_with_dense_path(self):
        X, y = make_clusters(n=900)
        sc = SpectralCluster(min_num_spks=1, max_num_spks=15, pval=0.012, min_pnum=6)
        # Dense reference: exactly the pre-sparse __call__ pipeline,
        # via the (unchanged) dense helper methods.
        sim = sc.p_pruning(sc.get_sim_mat(X))
        sim += sim.T
        sim *= 0.5
        emb, num = sc.get_spec_embs(sc.get_laplacian(sim))
        dense_labels = sc.cluster_embs(emb, num)
        sparse_labels = sc(X)
        self.assertGreater(adjusted_rand_score(dense_labels, sparse_labels), 0.99)

    def test_deterministic_repeated_calls(self):
        X, _ = make_clusters(n=900)
        first = SpectralCluster(min_num_spks=1, max_num_spks=15, pval=0.012)(X)
        second = SpectralCluster(min_num_spks=1, max_num_spks=15, pval=0.012)(X)
        np.testing.assert_array_equal(first, second)

    def test_dense_fallback_when_sparse_solver_fails(self):
        X, y = make_clusters(n=900)
        sc = SpectralCluster(min_num_spks=1, max_num_spks=15, pval=0.012, min_pnum=6)
        with mock.patch.object(cluster_cpu, '_sparse_spectral_embs',
                               side_effect=RuntimeError('no convergence')):
            labels = sc(X)
        self.assertGreater(adjusted_rand_score(y, labels), 0.95)

    def test_small_n_uses_dense_path(self):
        X, y = make_clusters(n=120)
        labels = SpectralCluster(min_num_spks=1, max_num_spks=15, pval=0.012)(X)
        self.assertEqual(labels.shape[0], X.shape[0])
        self.assertGreater(adjusted_rand_score(y, labels), 0.9)

    def test_disconnected_duplicated_points_no_crash(self):
        # Two duplicated orthogonal directions: pruned graph is
        # disconnected (multiple zero eigenvalues). Must still label.
        n = 800
        X = np.zeros((n, 192), dtype=np.float32)
        X[:n // 2, 0] = 1.0
        X[n // 2:, 1] = 1.0
        y = np.array([0] * (n // 2) + [1] * (n // 2))
        labels = SpectralCluster(min_num_spks=1, max_num_spks=15, pval=0.012)(X)
        self.assertGreater(adjusted_rand_score(y, labels), 0.95)

    def test_oracle_num_above_threshold(self):
        X, y = make_clusters(n=900)
        labels = SpectralCluster(min_num_spks=1, max_num_spks=15,
                                 pval=0.012, oracle_num=4)(X)
        self.assertEqual(len(np.unique(labels)), 4)
        self.assertGreater(adjusted_rand_score(y, labels), 0.95)


if __name__ == '__main__':
    unittest.main()
