# Replacing the UMAP step in Senko's long-audio clustering — research report

Date: 2026-12-11. Sources checked on this date unless a date is given with a claim.
Method: primary sources only (papers, official repos/releases, PyPI metadata),
plus one small local timing probe on this machine (section 2). No code was
changed and nothing was installed for this report.

## Bottom line

1. **Best thing to try first:** skip the dimension reduction. Build a cosine
   k-nearest-neighbour graph from the 192-dim embeddings and run community
   detection (Leiden/Louvain) on it. This is the form of the 2022 paper Senko
   already cites, minus the UMAP step. It would remove `umap`, `numba`, and
   `hdbscan` from the long-audio path, and it can be made deterministic with a
   fixed seed.
2. **Safe runner-up:** keep UMAP, but move to umap-learn 0.6.0 and use its new
   seeded parallel mode (`optimizer='adam'` with `random_state` set). The
   0.6.0 documentation says this mode is reproducible *while still running in
   parallel* — that removes the current forced choice between "fast" and
   "same result every run". Pair it with scikit-learn's built-in HDBSCAN to
   drop the separate `hdbscan` dependency.
3. **Best quality ceiling, but not a quick swap:** VBx clustering with a
   trained PLDA transform. It has the strongest published diarization numbers
   and is the current default in pyannote and DiariZen. But the PLDA transform
   must be trained for Senko's exact embedding model, so it is a project, not
   a drop-in.

## 1. What Senko does now (confirmed in code)

- `senko/diarizer.py` uses UMAP+HDBSCAN only when audio is at least 1200 s
  (20 min); shorter audio uses spectral clustering [1].
- Config (`senko/cluster/conf/umap_hdbscan.yaml`): `n_neighbors=40`,
  `n_components=60`, `metric='cosine'`, `min_dist=0.0`, HDBSCAN
  `min_samples=20`, `min_cluster_size=10`, then `CommonClustering` removes
  clusters under 4 members and merges centroid pairs with cosine ≥ 0.875 [1].
- `UmapHdbscan.__call__` sets no `random_state`. A code comment says why:
  seeding makes UMAP much slower on the version Senko uses [1]. Section 2
  confirms that cost on this machine.
- Senko already runs a dummy UMAP fit at startup (`diarizer.py`, warmup) just
  to pay the numba JIT cost early [1]. Any replacement that still uses numba
  keeps this wart.
- The class docstring cites Zheng & Suo (ICASSP 2022), "Reformulating Speaker
  Diarization as Community Detection" [1][2]. That paper's winning form was
  UMAP *then* Leiden community detection — see candidate 2 below.

## 2. Local timing probe (this machine, M1, existing venv only)

Setup: Senko's `.venv-bench` (Python 3.13, umap-learn 0.5.12, hdbscan 0.8.44,
scikit-learn 1.9.0). Synthetic points: 6 well-separated clusters in 192 dims,
length-normalised, within-cluster cosine ≈ 0.75. **All methods scored ARI 1.0
on this easy data, so these numbers say nothing about quality. They are speed
indicators only.** One run each; treat as rough.

| Measurement | Time |
|---|---|
| Import `umap` + `hdbscan` + scikit-learn (one cold-ish run) | 6.4 s |
| UMAP fit, N=1500, unseeded | 2.0 s |
| UMAP fit, N=1500, `random_state=42` | 4.9 s (×2.4 slower) |
| UMAP fit, N=4250, unseeded, JIT already warm | 2.8 s |
| UMAP fit, N=4250, unseeded, first fit in process (JIT compile inside) | 28.1 s |
| scikit-learn agglomerative (average linkage, cosine), N=4250 | 1.5 s |
| scikit-learn HDBSCAN on raw 192-dim cosine, N=4250 | 0.3 s |

Notes: the parent thread measured ~8.3 s for a real-data UMAP fit at N=4250;
real embeddings and cold caches cost more than this synthetic warm run. The
two hard facts that survive every caveat: (a) seeding UMAP 0.5.x costs about
2.4×, and (b) the first fit in a fresh process can cost ~10× a warm fit
because of numba JIT compilation.

## 3. Shortlist

| Candidate | What it is | Quality evidence (clustering/DER, not pictures) | Speed at N=1k–10k, dim 192 | Determinism | Maturity / license / macOS arm64 | Fit for Senko |
|---|---|---|---|---|---|---|
| **1. Leiden/Louvain on cosine kNN graph (no reduction)** | Skip UMAP. Build weighted cosine kNN graph (k≈40), run community detection [2] | Indirect but real: the cited paper proves graph methods on speaker embeddings beat spectral/AHC/k-means at ≥4 speakers — but with UMAP before the graph [2]. No DER paper found for the raw-cosine form (arXiv search, 2026-12-11). Raw-cosine clustering itself is production-proven: pyannote's AHC and VBx both cluster raw embeddings [5][6] | kNN search is fast (scikit-learn, already a dep). Leiden in C (igraph) is fast; pure-Python Louvain (networkx) speed at N=10k is unmeasured — prototype must time it | networkx Louvain takes a `seed` (verified in source) [11]. leidenalg also takes a seed — confirm exact kwarg in prototype | leidenalg 0.12.0 (2026-05-24) has arm64 wheels but is **GPL-3.0-or-later**; igraph 1.0.0 (2025-10-23) arm64 wheels, GPL [11]. networkx 3.7 (2026-09-21) BSD-3, pure Python [11] | Removes umap+numba+hdbscan. Unknown speaker count: yes (resolution parameter controls it — this is the main risk, it needs tuning). No noise label: every point is assigned; Senko's minor-cluster filter already handles junk [1] |
| **2. UMAP → Leiden (the paper's exact recipe)** | Keep Senko's UMAP-to-60-dims, replace HDBSCAN with Leiden on the reduced-space graph [2] | Strongest direct clustering evidence found: 500 simulated tests per speaker count — speaker-count accuracy at 4/6/8/10 speakers: UMAP-Leiden 0.90/0.85/0.84/0.80 vs spectral 0.83/0.62/0.45/0.27, AHC 0.70/0.61/0.55/0.46. Full-system DER at 4 speakers 17.1% vs 23.9% k-means (simulated NIST SRE meetings) [2] | Same UMAP cost as now, plus a fast graph step. Does not fix import/JIT or non-determinism | Same as UMAP today unless paired with candidate 3 | Same GPL question as candidate 1 for the Leiden step | Validated quality, but keeps every current pain point. Only worth it if candidate 1 fails and candidate 3's new optimiser disappoints |
| **3. umap-learn 0.6.0, `optimizer='adam'` + seed; scikit-learn HDBSCAN** | Upgrade UMAP; use the new Adam/momentum optimiser that is reproducible with a fixed seed *in parallel*; swap `hdbscan` package for `sklearn.cluster.HDBSCAN` [3][12] | No published speaker-clustering numbers for the new optimiser. It changes the embeddings vs 0.5.x (release notes warn the default will change in a future release), so Senko must A/B it — it is not a silent upgrade [3] | Expected similar to today's unseeded speed (parallel kept). No published benchmark found in the 0.6.0 notes — unmeasured [3] | **This is the headline fix.** 0.6.0 docstring: "Adam and momentum are reproducible with a fixed `random_state` while still optimizing in parallel." Legacy mode still drops parallelism when seeded [3]. Also 0.5.11 (2026-01-12) added a deterministic sort in kNN indices [3] | umap-learn 0.6.0 (2026-11-10), BSD-3, `py3-none-any` wheel, very active repo (pushed 2026-12-10) [3][11]. sklearn HDBSCAN exists since 1.3, BSD-3, arm64 wheels [12]. `hdbscan` 0.8.44 (2026-06-01) BSD with universal2 mac wheels [13] | Smallest change that fixes non-determinism and drops one dependency. Still pays numba import + JIT (section 2). DensMAP (built-in) is for density-faithful pictures — no clustering evidence, skip it |
| **4. Agglomerative clustering, average linkage, cosine threshold** | Cluster raw 192-dim embeddings directly; cut the dendrogram at a distance threshold. scikit-learn, already a dependency [5] | Production heritage: pyannote ships it (cosine default) [5]; BUT's VBx recipe uses it as the initialiser [4]; DiariZen offers it as an option [6]. But in Zheng & Suo's tests AHC had the worst speaker-count accuracy (0.32–0.77) [2] — threshold transfer across files is the known weakness | Local probe: 1.5 s at N=4250 [section 2]. Memory warning: pairwise distances grow as N² — at N=10,000 that is ~400 MB+ for the condensed matrix; prototype must check at max N | Deterministic (exact linkage, no RNG) | No new dependency. BSD-3 via scikit-learn [12] | Zero-dep fallback arm. Every point assigned (no noise label); Senko's post-steps handle the rest [1]. Keep as a comparison arm in the prototype, not the headline bet |
| **5. VBx (+ trained PLDA/LDA transform)** | Variational-Bayes HMM clustering over the embedding sequence, initialised by AHC. Needs a PLDA transform trained for the embedding extractor [4][5][6] | Strongest DER evidence in the field. Landini et al. (Computer Speech & Language 2022) report VBx beating prior methods on CALLHOME, AMI, DIHARD-II [4]. BUT recipe (oracle VAD): CALLHOME DER 4.42 forgiving / 14.21 fair; DIHARD-II 18.55 full [4]. Current pyannote default clustering is VBx (threshold 0.6, Fa 0.07, Fb 0.8 in `speaker_diarization.py`, checked 2026-12-11) with a shipped PLDA transform [5]. DiariZen defaults to VBx with a shipped PLDA directory [6]; its authors' ICASSP 2025 paper is the DiariZen system paper [6] | Iterations over frames×speakers in numpy/scipy — cheap. AHC initialiser dominates. DiariZen's VBx code is Apache-2.0, numpy/scipy only (updated 2025-04-28) [6] | Deterministic given the same initialisation (no RNG in the VB loop) | Code is reusable, but the blocker is data: Senko would need speaker training data and a training pipeline matched to its 192-dim extractor. pyannote/DiariZen ship transforms for *their* extractors, not Senko's [5][6] | Best long-term quality, worst fit now. A later project, not this swap |
| **6. PaCMAP** | UMAP-style sampler (near/mid/far pairs), `pacmap` package [7] | Journal paper (JMLR 2024) benchmarks are visualisation/kNN-classification style on image data — **no speaker or DER evidence found**. Flag: picture-quality evidence only [7] | Claims speed at large N, but it is also numba-based, so Senko keeps the JIT/import pain [7]. No N=1k–10k speaker-embedding timing found | `random_state` option exists in recent versions per README; same-seed run identity not verified in sources checked [7] | pacmap 0.9.1 (2026-03-02), Apache-2.0, `py3-none-any` wheel; repo active (pushed 2026-10-27) [7][11] | Drop-in shape (fit_transform → HDBSCAN), but no quality evidence for this job and no speed win where Senko hurts (import/JIT). Not recommended |
| **7. TriMAP** | Triplet-loss embedding (LargeVis descendant); classic version is numba-based [8] | Optimised for global structure in pictures. **No speaker/DER evidence found** [8] | New `TorchTRIMAP` (README news, 2026-08-18) supports CUDA/MPS/CPU via PyTorch — but Senko's macOS path has no torch dependency and the brief is CPU-only [8] | Not verified in sources checked | trimap 1.2.0 (2026-08-20), Apache-2.0, `py3-none-any` wheel [8][11] | Same numba pain as UMAP, picture-first evidence. Not recommended |
| **8. openTSNE / t-SNE** | Fast exact/Barnes-Hut t-SNE, C++ backed [9] | Visualisation tool. t-SNE + HDBSCAN is a known picture-making recipe, but t-SNE is biased toward making clusters look separate, and output is normally 2–3 dims — wrong shape for a 60-dim clustering space. **No DER evidence found** [9] | Fast, and no JIT (compiled, universal2 mac wheels in 1.0.4, 2025-10-27) [9][11] | Seedable, but irrelevant given the fit problem above | BSD-3-Clause, active repo (pushed 2026-12-04) [9][11] | Packaging is fine; the method fit is not. Not recommended |
| **9. NCVis** | Noise-contrastive embedding, HNSW graph [10] | Visualisation benchmarks only (1M-headline picture demos). **No speaker evidence** [10] | Fast in its demos, but stale | — | PyPI 1.5.13 is from 2023-11-24 and sdist-only; repo idle since 2023-11-25 [10][11] | Unmaintained. Avoid |

Also checked and set aside in one line each: **densMAP** (in umap-learn;
density-faithful pictures, no clustering evidence) [3]; **parametric UMAP**
(needs TensorFlow ≥ 2 — verified in the 0.6.0 source — and training a model
is pointless for one-file transductive clustering) [14]; **GPU UMAP**
(cuML/RAPIDS, torchdr referenced in umap-learn's own 0.5.10 notes of
2025-12-09) — outside Senko's CPU-only macOS target [3]; **scikit-learn
t-SNE** — same verdict as openTSNE with a weaker engine.

## 4. Ranked recommendation

### Top pick to prototype first: candidate 1 — Leiden/Louvain directly on the cosine kNN graph

Reasoning against the criteria:

- **Quality evidence:** the exact "raw cosine, no UMAP" form has no DER paper
  — stated plainly. But every ingredient is proven in production diarization:
  graph clustering on speaker embeddings (candidate 2's numbers [2]) and
  raw-cosine-space clustering (pyannote AHC/VBx init [5], BUT recipe [4]).
  The prototype below is designed to close exactly this evidence gap on
  Senko's own files before any commitment.
- **Speed:** removes the two measured pains — 6.4 s-class imports with numba,
  and the first-fit JIT spike (28.1 s locally) — plus the ~8.3 s real-data
  fit. kNN via scikit-learn (already a dep) at N=10k×192 is a seconds-class
  job; the graph step is sparse and memory-light.
- **Determinism:** fixed seed gives the same labels every run (networkx
  source-verified [11]; leidenalg to confirm in prototype). This directly
  fixes Senko's "bad audio gives inconsistent results" comment [1].
- **Packaging/license:** the one real cost. igraph/leidenalg ship arm64
  wheels [11] but are GPL — Senko is MIT, and a GPL dependency needs a
  deliberate decision. networkx Louvain is BSD-3 and pure Python [11]; if its
  speed at N=10k is acceptable, it is the clean-license version of the same
  idea. The prototype should time both.
- **Fit:** same input/output shape `(N,192) → labels`, unknown speaker count
  via the resolution parameter. Main risk: resolution→speaker-count mapping
  must be tuned on Senko's dev files (the 2022 paper also had to tune it [2]).
  No noise label — Senko's existing minor-cluster filter and cosine merge
  already assume every point gets a label [1], so this fits the current
  post-processing unchanged.

### Runner-up: candidate 3 — umap-learn 0.6.0 (`optimizer='adam'`, seeded) + scikit-learn HDBSCAN

Choose this if the prototype shows raw-graph clustering loses DER, or if the
GPL question blocks candidate 1. It keeps Senko's validated UMAP quality
shape, fixes determinism at (per the 0.6.0 docs) no parallel-speed cost [3],
and drops the `hdbscan` package for scikit-learn's built-in [12]. Costs: still
pays numba import/JIT; the new optimiser changes embeddings, so it needs its
own DER A/B; no published speed numbers for the new mode were found [3].

### Later, if quality becomes the bottleneck: candidate 5 (VBx + PLDA)

Strongest DER record and the field's current default [4][5][6], but it needs
trained PLDA/LDA matched to Senko's embedding model. That is a training-data
project. Revisit only with embeddings cached and a dev set in hand.

## 5. Prototype experiment for this machine (next step, not done here)

**Goal:** one decisive comparison on Senko's own long files. Fail-safe: if no
arm beats the bar, Senko keeps today's path (optionally with candidate 3).

- **Data:** reuse Senko's existing evaluation/long-audio fixtures. Pick 4–6
  files ≥1200 s (or the files behind the parent thread's 4250-point
  measurement), covering 2–8 speakers and N from ~1k to the largest available
  (aim ≥6k to stress memory). Dump `(embeddings float32 [N,192], reference
  segment labels)` once per file with the current embedding stage; cache to
  disk. Do not use synthetic clusters for the quality verdict (section 2's
  data was too easy to separate any methods).
- **Arms** (same cached embeddings, same `CommonClustering` post-steps after
  the clustering stage, so only the stage itself varies):
  - A. Baseline: current UMAP (unseeded) + hdbscan package. Run twice.
  - B. Leiden-direct: scikit-learn cosine kNN (k=40, symmetrised union,
    weight = cosine clipped at 0) → leidenalg, resolution grid
    {0.2, 0.5, 1.0, 1.5}, fixed seed, run twice (identity check).
    *Note: installing leidenalg/igraph into a scratch venv is part of the
    prototype phase; it was not done for this report.*
  - C. Same graph → networkx `louvain_communities(resolution=grid, seed=42)`.
  - D. scikit-learn agglomerative, average linkage, cosine, distance
    threshold grid {0.25, 0.35, 0.45}.
  - E. (Phase 2, only if needed) umap-learn 0.6.0 `optimizer='adam'` +
    `random_state=42` + scikit-learn HDBSCAN.
- **Metrics per file per arm:** DER via Senko's evaluation harness (or
  pyannote-metric if already available locally); speaker-count error;
  ARI/NMI against reference labels; wall time split into import vs fit, cold
  and warm process; peak memory (`/usr/bin/time -l`); agreement between
  repeat runs (ARI of run1 vs run2 labels).
- **Pass bar (promote candidate 1):** DER within +0.5 absolute points of
  baseline A on at least 4 of 6 files, speaker-count error no worse than A,
  warm stage time ≤3 s at N=4250, repeat-run ARI ≥0.99, and peak memory sane
  at the largest N. Pick the winning resolution/threshold per arm on 2 dev
  files, freeze it, then judge on the rest (no per-file tuning).
- **Hygiene:** one file at a time, `nice`, hard timeout per run (≤60 s),
  results appended to a CSV after each file so a stop loses nothing.

## 6. Hype / unready — avoid for now

- **ScaleMAP** (arXiv:2605.30597, 2026-05-28) and **CosMAP** (2026): brand-new
  visualisation methods (transcriptomics/hyperspectral demos). No speaker
  evidence, no packaged Python release found in this search. Watchlist only
  [15].
- **ParamRepulsor** (NeurIPS 2024, from the PaCMAP team): parametric, PyTorch/
  GPU-first. Wrong shape for single-file CPU clustering [7].
- **TorchTRIMAP / torchdr / cuML GPU UMAP:** real speedups, wrong target —
  Senko's macOS path is CPU-only with no torch dependency [3][8].
- **NCVis:** unmaintained since Nov 2023, sdist-only [10][11]. **LargeVis on
  PyPI** is a `0.0.0.0.1` placeholder (checked 2026-12-11) [11].
- **Parametric UMAP:** TensorFlow requirement + training overhead, no gain for
  transductive clustering [14].
- Any method whose evidence is only pictures (trustworthiness, kNN-class
  scores on MNIST/CIFAR, pretty plots): PaCMAP, TriMAP, openTSNE and NCVis
  all sit here for speaker work [7][8][9][10]. They may be good visualisers;
  that is not the evidence Senko needs.

## 7. Evidence-quality notes (read before quoting numbers)

- Zheng & Suo [2] is simulated meetings from NIST SRE segments, not a public
  benchmark; their AHC/spectral baselines used eigenvalue/dev-set counting
  rules. Direction (graph > spectral at many speakers) is credible; exact DER
  values are not transferable to Senko.
- VBx DERs [4] use oracle VAD and BUT's own x-vector extractors. They prove
  the method class, not the number Senko would get.
- pyannote/DiariZen defaults [5][6] are checked from live `main` branches on
  2026-12-11; defaults can change.
- Section 2 timings are one synthetic run each. The seeded-vs-unseeded ratio
  (×2.4) and the JIT spike are the robust parts; absolute seconds will differ
  on real data (parent thread: ~8.3 s real fit at N=4250).
- Wheel/license facts are from PyPI metadata read 2026-12-11 [11]. "Universal2"
  mac wheels include an arm64 slice.

## Sources

1. Senko code (local, branch `bench/load-times`): `senko/cluster/cluster_cpu.py`
   (`UmapHdbscan`, `CommonClustering`), `senko/cluster/conf/umap_hdbscan.yaml`,
   `senko/diarizer.py` (1200 s gate, warmup). ~/Development/senko.
2. Zheng & Suo, "Reformulating Speaker Diarization as Community Detection With
   Emphasis On Topological Structure", ICASSP 2022, arXiv:2204.12112
   (2022-04-26). https://arxiv.org/abs/2204.12112 — Tables 1–2 quoted in §3.
3. umap-learn: 0.6.0 release (2026-11-10)
   https://github.com/lmcinnes/umap/releases/tag/release-0.6.0 ; 0.6.0 source
   `umap/umap_.py` (optimizer/`random_state` docstring) via tag
   `release-0.6.0`; 0.5.11 (2026-01-12) deterministic-sort note; 0.5.10
   (2025-12-09) torchdr GPU reference. Repo pushed 2026-12-10.
4. Landini et al., "Bayesian HMM clustering of x-vector sequences (VBx)…",
   Computer Speech & Language 2022, arXiv:2012.14952 (2020-12-29)
   https://arxiv.org/abs/2012.14952 ; BUT VBx repo + DER table
   https://github.com/BUTSpeechFIT/VBx (pushed 2024-01-15).
5. pyannote-audio (main, checked 2026-12-11):
   `src/pyannote/audio/pipelines/clustering.py` (Agglomerative cosine default,
   VBxClustering) and `speaker_diarization.py` (default `clustering=
   "VBxClustering"`, params threshold 0.6 / Fa 0.07 / Fb 0.8);
   `src/pyannote/audio/utils/vbx.py` (`vbx_setup` loads shipped transform +
   PLDA files). https://github.com/pyannote/pyannote-audio
6. DiariZen (BUT SpeechFIT): https://github.com/BUTSpeechFIT/DiariZen
   (pushed 2026-08-04) — `diarizen/clustering/VBx.py` (Apache-2.0, rev.
   2025-04-28, numpy/scipy), `diarizen/pipelines/inference.py` (default
   VBxClustering, shipped PLDA dir, `lda_dim`). System paper: Han et al.,
   "Leveraging Self-Supervised Learning for Speaker Diarization", ICASSP 2025
   (venue/year via OpenAlex, checked 2026-12-11).
7. PaCMAP: JMLR 2024 paper (as cited in the PyPI description);
   https://github.com/YingfanWang/PaCMAP (master, pushed 2026-10-27);
   PyPI `pacmap` 0.9.1 (2026-03-02), Apache-2.0, py3-none-any wheel.
8. TriMAP: Amid & Warmuth 2019 (arXiv/OpenAlex 2019);
   https://github.com/eamid/TriMAP (pushed 2026-08-20; README news 2026-08-18
   TorchTRIMAP CUDA/MPS/CPU); PyPI `trimap` 1.2.0 (2026-08-20), Apache-2.0.
9. openTSNE: https://github.com/pavlin-policar/openTSNE (pushed 2026-12-04);
   PyPI `openTSNE` 1.0.4 (2025-10-27), BSD-3-Clause, universal2 mac wheels.
10. NCVis: arXiv:2001.11411 (2020-01-30) https://arxiv.org/abs/2001.11411 ;
    PyPI `ncvis` 1.5.13 (2023-11-24, sdist only); repo pushed 2023-11-25.
11. PyPI metadata (read 2026-12-11): `umap-learn` 0.6.0 BSD `py3-none-any`;
    `hdbscan` 0.8.44 (2026-06-01) BSD universal2; `leidenalg` 0.12.0
    (2026-05-24) GPL-3.0-or-later, `macosx_11_0_arm64` abi3 wheel; `igraph`
    1.0.0 (2025-10-23) GPL, arm64 wheel; `networkx` 3.7 (2026-09-21) BSD-3;
    `python-louvain` 0.16 (2022-01-29, stale); `largevis` 0.0.0.0.1
    placeholder. networkx `louvain_communities(..., seed=...)` signature:
    `networkx/algorithms/community/louvain.py` on main.
12. scikit-learn: `sklearn.cluster.HDBSCAN` docstring "versionadded 1.3"
    (verified in venv scikit-learn 1.9.0); PyPI `scikit-learn` 1.10.0
    (2026-12-09) BSD-3-Clause with macosx arm64 wheels.
13. `hdbscan` PyPI files for 0.8.44 incl. `macosx_10_9_universal2` wheels (above).
14. umap-learn 0.6.0 `umap/parametric_umap.py`: "requires Tensorflow >= 2.0"
    import guard.
15. ScaleMAP: arXiv:2605.30597 (2026-05-28) https://arxiv.org/abs/2605.30597
    (abstract: transcriptomics/hyperspectral benchmarks). CosMAP: arXiv 2026
    (title/venue via OpenAlex search, checked 2026-12-11).
16. Upstream 3D-Speaker (for lineage): https://github.com/modelscope/3D-Speaker
    (pushed 2025-12-08); its `cluster.py` still defines `UmapHdbscan` — Senko's
    copy. Checked 2026-12-11.
