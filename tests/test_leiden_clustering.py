"""Tests for the Leiden long-audio clustering prototype.

Run with: python -m unittest tests.test_leiden_clustering -v
Requires the package dependencies (numpy, scipy, scikit-learn,
scikit-network, pyyaml) and a dev build present, like importing senko
itself. Synthetic clusters only prove plumbing/determinism/speed shape;
real-data DER validation is still the promotion gate (see
PERFORMANCE.md "Open directions").
"""

import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from sklearn.metrics import adjusted_rand_score

from senko.cluster.cluster_cpu import CommonClustering, LeidenCluster
from senko.diarizer import Diarizer


def make_clusters(n_per=150, k=4, sigma=0.55, seed=0, dim=192):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    X, y = [], []
    for i in range(k):
        pts = centers[i] + sigma * rng.normal(size=(n_per, dim)) / np.sqrt(dim) * 3
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        X.append(pts)
        y += [i] * n_per
    return np.vstack(X).astype(np.float32), np.array(y)


class TestLeidenCluster(unittest.TestCase):
    def test_recovers_well_separated_clusters(self):
        X, y = make_clusters()
        labels = LeidenCluster()(X)
        self.assertEqual(labels.shape[0], X.shape[0])
        self.assertEqual(len(np.unique(labels)), 4)
        self.assertGreater(adjusted_rand_score(y, labels), 0.95)

    def test_deterministic_for_fixed_seed(self):
        X, _ = make_clusters()
        labels1 = LeidenCluster(seed=0)(X)
        labels2 = LeidenCluster(seed=0)(X)
        np.testing.assert_array_equal(labels1, labels2)

    def test_common_clustering_post_steps(self):
        # Same post-processing as the UMAP long path: minor-cluster
        # filter + merge_by_cos from the YAML configs.
        X, y = make_clusters()
        labels = CommonClustering(
            cluster_type='leiden', mer_cos=0.875, min_cluster_size=10,
            n_neighbors=30, resolution=1.0, modularity='newman', seed=0,
        )(X)
        self.assertEqual(len(np.unique(labels)), 4)
        self.assertGreater(adjusted_rand_score(y, labels), 0.95)

    def test_k_larger_than_n_is_capped(self):
        X, _ = make_clusters(n_per=6, k=2)
        labels = LeidenCluster(n_neighbors=30)(X)
        self.assertEqual(labels.shape[0], X.shape[0])

    def test_empty_graph_raises_for_fallback_caller(self):
        # Mutually opposite embeddings: every cosine weight clips to 0,
        # so the diarizer's UMAP fallback is responsible for raising
        # this ValueError path into a usable result.
        X = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            LeidenCluster()(X)

    def test_leiden_yaml_constructs(self):
        import yaml

        path = Path(__file__).parent.parent / 'senko' / 'cluster' / 'conf' / 'leiden.yaml'
        args = yaml.safe_load(path.read_text())['cluster']['args']
        self.assertEqual(args['cluster_type'], 'leiden')
        cluster = CommonClustering(**args)
        X, y = make_clusters(n_per=60)
        labels = cluster(X)
        self.assertGreater(adjusted_rand_score(y, labels), 0.95)


class StubCluster:
    def __init__(self, labels=None, error=None):
        self.labels = labels
        self.error = error
        self.calls = 0

    def __call__(self, embeddings):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.labels


def bare_diarizer(leiden, umap):
    d = Diarizer.__new__(Diarizer)
    d.quiet = True
    d._loaded = True            # skip _ensure_loaded
    d._clustering_loaded = True  # skip _ensure_clustering
    d._warmup = False
    d._umap_warmed = True        # skip the UMAP dummy warmup fit
    d.spectral_cluster = StubCluster(labels=np.zeros(8, dtype=int))
    d.leiden_cluster = leiden
    d.umap_hdbscan_cluster = umap
    return d


class TestLongAudioWiring(unittest.TestCase):
    def setUp(self):
        self.embeddings = np.random.default_rng(0).normal(size=(8, 192)).astype(np.float32)
        self.subsegments = [(0.0, 1300.0)]  # >= 1200s: long-audio path

    def test_leiden_used_for_long_audio(self):
        leiden = StubCluster(labels=np.array([0, 0, 1, 1, 0, 1, 0, 1]))
        umap = StubCluster(labels=np.zeros(8, dtype=int))
        d = bare_diarizer(leiden, umap)
        with mock.patch.dict(os.environ, {}, clear=True):
            d._perform_clustering(self.embeddings, self.subsegments)
        self.assertEqual(leiden.calls, 1)
        self.assertEqual(umap.calls, 0)

    def test_umap_fallback_when_leiden_raises(self):
        leiden = StubCluster(error=ValueError('empty graph'))
        umap = StubCluster(labels=np.array([0, 0, 1, 1, 0, 1, 0, 1]))
        d = bare_diarizer(leiden, umap)
        with mock.patch.dict(os.environ, {}, clear=True):
            d._perform_clustering(self.embeddings, self.subsegments)
        self.assertEqual(leiden.calls, 1)
        self.assertEqual(umap.calls, 1)

    def test_env_forces_umap(self):
        leiden = StubCluster(labels=np.zeros(8, dtype=int))
        umap = StubCluster(labels=np.array([0, 0, 1, 1, 0, 1, 0, 1]))
        d = bare_diarizer(leiden, umap)
        with mock.patch.dict(os.environ, {'SENKO_LONG_CLUSTERING': 'umap'}, clear=True):
            d._perform_clustering(self.embeddings, self.subsegments)
        self.assertEqual(leiden.calls, 0)
        self.assertEqual(umap.calls, 1)


if __name__ == '__main__':
    unittest.main()
