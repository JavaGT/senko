# Senko performance notes

This fork (JavaGT/senko) carries a reconciled set of cold-load and hot-path
optimizations developed on two machines in December 2026: an Admin MacBook
Air (M1, branch `bench/load-times`) and a Server Mac mini (M4, branch
`perf/cold-load`). Both started from upstream `1bcb090`. The Admin-side
measurements live in [LOADTIME-NOTES.md](LOADTIME-NOTES.md); clustering and
dataset research from that sprint is in the repo-root research docs
(`HIGH-DIM-CLUSTERING-RESEARCH.md`, `DATASETS-RESEARCH.md`,
`GPU-CLUSTERING-RESEARCH.md`, `GT-EXPERIMENTS.md`, `UMAP-RESEARCH.md`).

## Headline numbers

Timings are for `Diarizer(device='coreml')` on macOS unless stated. The
Server machine was heavily loaded during measurement (load average 10–140),
so its absolute seconds are directional; the Admin numbers are controlled
medians. Structure (what work was removed) is the reliable part.

| Metric | Stock | After | Machine / note |
| --- | --- | --- | --- |
| `import senko` | 0.43 s | 0.05 s (Admin) / 0.15 s (Server) | lazy colour-science, numba, sklearn, psutil |
| `Diarizer(warmup=False)` construct | 5.24 s | ~0 s (lazy) | Admin median of 3 |
| `Diarizer(warmup=True)` construct | 14.3 s | 1.7 s (Admin) | stock paid an 8.3 s UMAP dummy fit + 64 predicts |
| Cold single-file total (import + construct + first diarize) | ~5.8 s | ~1.2 s (Admin, warm cache) | first-ever run pays one-off CoreML/numba compiles |
| CoreML embeddings model load | ~4.0 s every process | 0.23–0.36 s | precompiled `.mlmodelc` vs per-process `.mlpackage` compile |
| Resident startup to ready | ~5.6 s (external bench worker) | 0.82 s (Admin) | in-package `senko.resident` |
| Steady-state diarize (short clip) | ~0.1 s | unchanged | already fast; wins are in load and long files |
| Spectral clustering, N=2000 | 3.01 s | 2.71 s | subset eigen + vectorized pruning/filters (Server) |
| Spectral clustering, sparse eigensolve N=2000 | 2.02 s | 0.44 s (stage) | chunked top-k CSR + sparse Lanczos; min-of-reps on a heavily loaded Server (within-run ratios reliable, absolutes inflated). N=1000: 0.27 s → 0.18 s |
| Fbank extraction, dense 2000 subsegments | 0.51 s | 0.14 s | window/mel/scratch caching (Server) |
| Clustering step, long files (UMAP path) | 1.7–2.8 s | 0.02–0.03 s with Leiden alternative | research result, not yet integrated; see below |

## What changed

### Cold load (the big win)

Stock Senko recompiled the CAM++ `.mlpackage` into a fresh temp directory on
every process start (~4 s), imported colour-science, numba, sklearn, umap
and hdbscan at module import, and with the default `warmup=True` ran 64
dummy predicts plus a full UMAP+HDBSCAN fit on 4250×192 random points
(~8–9 s) — including for 10-second clips that use the spectral path.

Now:

- The embeddings model ships as a precompiled `.mlmodelc`, generated from
  the `.mlpackage` at wheel-build time by CMake and required in Apple
  wheels (with a loud warning + `.mlpackage` fallback if compilation is
  unavailable). A Swift fallback compiles the `.mlpackage` itself via
  `MLModel.compileModel(at:)` when no compiled artifact is present.
- Embeddings run through a small Swift bridge (`senko/embed_coreml.py` +
  extensions in `senko/vad_coreml/vad_lib.swift`) instead of coremltools;
  coremltools remains only as a deeper fallback. Predicts write into
  preallocated buffers (`predict_into`) with pooled Swift-side arrays.
- `Diarizer()` construction loads nothing. `_ensure_loaded()` (VAD +
  embeddings + fbank, with VAD and embeddings loads concurrent on CoreML)
  runs after audio validation; clustering (and sklearn) loads at first
  clustering use. A bad file is now rejected in ~0 s instead of after a
  full load. `warmup=True` costs 1 predict; the UMAP dummy size is 512
  rows and only runs on the first ≥1200 s file.
- Lazy imports throughout: colour-science only for `generate_colors`,
  psutil only off macOS (and marker-gated in packaging), numba patch
  deferred to `config.ensure_numba_cache()`, umap/hdbscan only inside the
  UMAP clustering call, sklearn only inside the cluster functions.

### Per-file hot path

- Single-read audio: `diarize()` validates and reads the WAV once, then
  runs the in-memory pipeline (`vad_process_samples`,
  fbank-from-memory). Previously the file was decoded three times.
- C++ fbank: Povey window cached (was 400 `pow()` calls per frame),
  mel table by const-ref (was copied per subsegment), per-frame scratch
  hoisted, one `FeatureComputer` per extractor handle, uninitialized
  result buffer with ownership transfer to the C wrapper (was three
  full-buffer copies), zero-copy spans for in-memory audio, and exact
  FFT index arithmetic (one modulo is provably a no-op).
- Swift VAD post-processing: direct argmax over the raw model output
  (speech ⇔ argmax ≠ 0) instead of nested-array copies plus a binarized
  re-scan; pooled buffers only memset their unwritten tail.
- Python: in-place int16 normalization (exact power-of-two scales),
  `np.unique(return_inverse=True)` label remap, preallocated embedding
  outputs.

### Clustering

- Spectral: `argpartition` pruning (same counts/semantics, ties may
  differ at the cutoff), subset `scipy.linalg.eigh` (first
  `max_num_spks+1` eigenpairs; NumPy fallback), in-place symmetrize and
  Laplacian (bit-identical, ~64 MB less peak at N=2000), batched
  minor-cluster reassignment, one-pass `bincount` centres (bit-exact
  per-column accumulation). Mirrored in `cluster_gpu.py`.
- Spectral, large N (≥700 embeddings): the pruned affinity is ~98%
  zeros, so for large N the dense subset eigensolve is replaced by a
  chunked top-k CSR affinity build (same keep-counts/symmetrisation,
  never materialises N×N) plus sparse Lanczos (`eigsh`,
  `which='SM'`, seeded start vector for determinism) for the same
  first `max_num_spks+1` eigenpairs, then the identical eigengap
  count and KMeans. Measured stage speedup 4.6× at N=2000 (eigensolve
  1.54 s → 0.20–0.27 s), 1.5× at N=1000; labels identical to the
  dense path on synthetic fixtures (ARI 1.000, Δλ ≤ 6e-5). Any
  sparse failure (non-convergence, denser-than-expected pruning)
  falls back to the dense path above. KMeans `n_init` is pinned to
  1 (the modern sklearn default with k-means++, but the dependency
  is unpinned and older versions default to 10 inits). Real-data
  DER A/B still pending, as for Leiden promotion below.
- CPU UMAP deliberately stays unseeded (seeding forces single-threaded
  UMAP; see the comment in `cluster_cpu.py`).

### Packaging

- Wheels ship only the model files the platform executes (Apple: compiled
  embeddings + `.mlpackage` fallback only if compilation failed, VAD
  `.mlmodelc`; non-Apple: CUDA/CPU torch weights). macOS install drops
  ~60 MB of never-executed models.
- `soundfile` removed from base dependencies (only `evaluation/` uses it,
  and it already lists it).

### Batch / resident use

- `Diarizer.diarize_many(paths)` — load once, diarize many files.
- `python -m senko.resident` / `senko-resident` console script — a
  load-once worker: one WAV path per stdin line, one JSON result per
  stdout line, `{"ready": true, "load_s": ...}` handshake, per-file
  errors don't kill the worker. This is the right shape for callers that
  would otherwise pay model load per file.

## Verification

Every optimization above is fixture-verified bit-identical unless noted:

- Embeddings: CompiledMLModel vs `.mlpackage` vs Swift bridge max diff 0.0
  on identical inputs; diarize segments identical on test clips.
- Fbank features: per-subsegment max diff 0.0 before/after the C++ changes.
- VAD segment lists identical before/after the Swift rewrite.
- Clustering: labels, pruning counts, and minor-filter results identical
  on fixed-seed fixtures (CPU and GPU mirrors). Sparse spectral:
  `tests/test_spectral_clustering.py` (agreement with the dense path,
  determinism, small-N dense path, dense fallback, disconnected
  graph); sparse-vs-dense affinity max diff ~1e-7 on a fixture.
- Wheel staging: with the compiled model removed, CMake regenerates it at
  configure time and the staged wheel contains it (and not the duplicate
  `.mlpackage`); with the compiled model unavailable, the `.mlpackage`
  fallback path still diarizes correctly.
- Cold-load bench: `scripts/bench-cold-load.py` (fresh process per run,
  JSON receipt with machine load recorded).

## Tried and rejected

- **Wider subsegment spacing (0.75 s / 1.0 s vs 0.6 s).** On a clean
  synthetic clip it changes nothing (silence gaps pin every boundary). On
  full Bluey episodes (S02E01, S01E01) it fragments turns (72 → 96 turns,
  phantom speaker), merges passages (one turn growing +17.5 s), loses
  speakers (6 → 4), and moves boundaries by up to 12.4 s. The authors'
  `accurate` mode already uses a *denser* 0.483 s shift — spacing is a
  quality parameter, not a free speed lever. Keep 0.6 s.
- **INT8 / palette quantization of CAM++.** INT8 linear quantization works
  mechanically (14.4 MB → 7.9 MB, embedding cosine ≥ 0.995, segments
  unchanged on the test clip) but saves no RAM (weights dequantize to
  FP16 in memory) and no measurable speed (9.3 vs 10.6 ms predict, within
  noise). Palette-4 collapses fidelity (cosine ~0.6). Neither ships
  without an OpenBench DER/SCA run (`evaluation/` in this repo; datasets
  not present locally).
- **Model-level CoreML variants (measured, rejected 2026-12-15).**
  The shipped CAM++ graph is already FP16 in the MIL. Re-exporting
  it here took three further candidates off the table, all measured
  through the Swift bridge on the M4 (interleaved runs; machine
  heavily loaded, absolutes inflated): (a) `computeUnits=.all`
  vs the shipped `.cpuAndNeuralEngine` — no difference (6.7–7.6 ms
  per batch-16 both ways, outputs bit-identical; CPU-only is
  129 ms, so the ANE path is genuinely engaged); (b) a statically
  shape-(32,150,80) re-export — 0.62 ms/utterance vs 0.41–0.66 for
  batch-16 interleaved, i.e. no throughput gain (batch-16 already
  saturates), outputs bit-identical per row; (c) BatchNorm folding
  via `torch.jit.optimize_for_inference` — the exported model is
  byte-identical to the plain export (most CAM++ batch norms are
  pre-activation, and the ANE compiler fuses what remains). A
  re-exported model also costs a one-off 15–56 s ANE compile on
  first load per machine (compile-cache keyed on the graph), which
  any model change would re-impose on every user. Exact FLOP census
  from the MIL: 0.81 GMAC/utterance, of which the FCM head is 45%.
- **GPU/ANE clustering.** At Senko sizes (N ≈ 1k–10k embeddings) the
  distance matmul is already Accelerate-threaded CPU work (200 ms at
  N=10k); GPU/ANE would save ≤ ~0.5 s at maximum N and nothing at
  N ≤ 4250. No maintained Metal library does Leiden/HDBSCAN, and the ANE
  cannot run eigensolvers or data-dependent loops. Stay on CPU. Details:
  `GPU-CLUSTERING-RESEARCH.md`.
- **Fbank frame/mel changes.** The 10 ms hop / 80 mel / 150-frame contract
  is the trained model's input shape; changing it needs retraining, not
  tuning.

## Open directions (not implemented)

- **Leiden clustering instead of UMAP+HDBSCAN for ≥1200 s audio.**
  Research (`HIGH-DIM-CLUSTERING-RESEARCH.md`, `GT-EXPERIMENTS.md`):
  scikit-network's BSD Leiden on a cosine kNN graph matched UMAP on
  identical embeddings at ~100× less time (0.02–0.03 s vs 1.7–2.8 s),
  seeded and deterministic, and fixed the one spectral over-split in the
  ground-truth pack. Not yet validated on real data: the experiment used
  Dugué modularity (sknetwork default) rather than the recommended
  `newman` variant, and the resolution sweep read ground truth. Named
  next steps: AMI-IHM real-data A/B, a no-ground-truth γ plateau selection
  rule, and a `pyannote.metrics` cross-check of the local DER scorer.
  **Prototype implemented** on branch `prototype/leiden-long-clustering`:
  `LeidenCluster` (chunked cosine kNN, k=30, clipped weights, symmetric
  union, seeded `newman` Leiden via scikit-network) behind the existing
  `CommonClustering` interface, used for ≥1200 s audio with automatic
  UMAP+HDBSCAN fallback (`SENKO_LONG_CLUSTERING=umap` forces the old
  path). Synthetic-only validation so far: ARI 1.000, deterministic
  repeats, ~0.3 s at N=1800 and ~1.2 s at N=4252 including graph build
  (machine heavily loaded). Promotion still gated on the real-data
  A/B and plateau rule above; `tests/test_leiden_clustering.py` covers
  plumbing, determinism, and the fallback wiring.
- **Blockwise processing for hour-long files** (fbank→embeddings in
  blocks, one global clustering): peak memory drops ~0.29 GB per buffer
  per hour of speech, bit-identical results. Not yet implemented.
- **Idle-machine timing re-measure** of the concurrent-load change; the
  Server numbers above were taken under load 10–140.
- **Shared FCM+TDNN trunk across overlapping subsegments** (model
  split): the head+TDNN before the first CAM gate is time-local and
  is 47% of CAM++ MACs, recomputed ~2.5× by window overlap. Running
  it once per VAD segment and slicing per-window features for the
  blocks would cap at ~1.4× the embeddings stage (the CAM gates
  pool over the whole window, so nothing past the first gate can be
  shared exactly), needs a split two-model export plus Swift
  windowing work, and is only near-exact at window edges (receptive
  field vs zero-padding) — needs real-data DER validation that
  does not exist locally yet.
- **Fbank compute-once across overlapping subsegments** (C++): frames
  are recomputed ~2.44× due to the 1.5 s window / 0.6 s shift overlap;
  per-frame ops are local and only the column-mean step is
  subsegment-global, so a frame-index-keyed cache would be
  bit-identical. Ceiling is small (fbank ≤ ~0.15 s per 2000
  subsegments already; ≤ ~1.2× slice), so it waits behind the
  clustering work above.
- **Torch-path cold-start re-measure**: every timing in this file is
  CoreML; the CUDA/CPU-torch path (torch import, `jit.load`, 4×
  batch-80 warmup predicts, Silero single-thread VAD) has never been
  stage-timed in this repo, and is the only regime where embeddings
  could plausibly dominate ≥90% of runtime.
- **CI gate** around `scripts/bench-cold-load.py` (ratio-based, with the
  load guard), and per-arch CI builds for the compiled CoreML artifact.

## Provenance

Reconciled 2026-12-11 from two clones of upstream `1bcb090`:

- Server Mac mini: branch `perf/cold-load` (12 commits: cold-load,
  single-read audio, fbank/vad/clustering hot paths, Swift bridge,
  packaging, bench script).
- Admin MacBook Air: branch `bench/load-times` (6 commits: runtime
  compile cache — superseded here by build-time compilation — lazy
  imports, Swift bridge variant — superseded by the integrated bridge —
  load-time notes, resident worker — kept).

Only code, docs, and the bench script were reconciled. Experiment data
packs (`.bench-probes/`, ~850 MB on the Admin machine) were intentionally
not committed.
