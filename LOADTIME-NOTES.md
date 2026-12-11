# Senko load-time notes

Why cold Senko runs are slow, what changed, and the measured proof.
Measured 2026-12-11 on an Admin MacBook Air (M1, 8 GB, macOS) in a fresh
clone at branch `bench/load-times`. No push, no PR — local commits only.

Code commit: `2b1ca87` ("Cut cold load time: CoreML compile cache, lazy
heavy imports, cheaper warmup"). This notes file follows it.

## Profile: where stock construction time goes

Stock senko 0.1.0, fresh process each probe. `Diarizer(warmup=False)`
construction measured **5.24 s** (median of 3); `import senko` **0.43 s**;
actual diarize of a 55 s clip 0.09–0.15 s. So ~97% of a cold single-file
run is loading, matching `docs/SENKO-LOADING.md` in the bench repo.

Step-by-step (each in its own fresh process):

| Step | Time | Notes |
| --- | --- | --- |
| `ct.models.MLModel(camplusplus_batch16.mlpackage)` | 4.81 s | incl. `import coremltools` 0.79 s → model load itself ~4.0 s, **every process** (3 repeats: 4.80–4.84 s) |
| `import senko.cluster.cluster_cpu` marginal (after `import senko`) | ~0.67 s | sklearn + umap (numba-cached) + hdbscan; standalone `import umap` is 3.49 s when the senko numba cache is not in play |
| VAD CoreML (Swift lib + precompiled `.mlmodelc`) | 0.07 s | already compiled-artifact based; not a problem |
| fbank `ctypes.CDLL` + extractor create | 0.002 s | negligible |
| YAML configs + cluster object construction | trivial | the cost is the imports above, not the objects |
| `import senko` total | 0.42–0.57 s | `senko.colors`→colour-science 0.33 s cumulative (`-X importtime`); numba via `senko.config` ~0.18 s (isolated `import numba` 0.12 s, `import colour` 0.34 s) |
| Warmup extra (`warmup=True` construct 14.3 s vs 5.24 s) | +8.7–9.2 s | UMAP+HDBSCAN fit on 4250×192 random points = **8.28 s**; 64× embedding predicts = 0.52 s |

Root cause of the big one: `ct.models.MLModel("….mlpackage")` compiles the
package into a **fresh temp directory on every load**
(`get_compiled_model_path()` showed a new UUID dir each run), so neither
coremltools nor the OS CoreML runtime cache ever hits. The VAD model in
this same package already ships as a precompiled `.mlmodelc` and loads in
0.07 s — the embeddings model just never got the same treatment.

No `coremlc` CLI on this machine (`xcrun --find coremlc` fails; no Xcode),
but coremltools 9 compiles in-process: `compile_model(mlpackage, dest)`
took **0.195 s** and produced a 14 MB `.mlmodelc`.

## Changes (commit `2b1ca87`)

1. **Compiled-CoreML cache** (`senko/diarizer.py`, `senko/config.py`):
   compile the embeddings `.mlpackage` **once** into a deterministic
   `.mlmodelc` under `~/.cache/senko/coreml/`, keyed by SHA-256 of all
   package files + coremltools version + arch; load via
   `CompiledMLModel`. Install is atomic (temp dir + rename, marker file);
   any failure falls back to the stock `MLModel(.mlpackage)` load.
   `SENKO_DISABLE_COREML_CACHE=1` forces the stock path.
2. **Lazy embedding-model load**: `embeddings_model` is now a property
   (readable/writable as before) loaded on first use;
   `Diarizer(..., warmup=True)` still loads eagerly at construction.
   New `ensure_loaded()` for resident callers that want the cost paid
   before the first file. `Diarizer(device, vad, clustering, warmup,
   quiet, mer_cos)` signature unchanged.
3. **Lazy heavy imports**: sklearn/umap/hdbscan import at first clustering
   use (`cluster_cpu.py`; UMAP only for ≥20 min audio, so short clips
   never pay for umap at all); the numba `njit(cache=True)` patch moves
   to `config.ensure_numba_cache()`, called just before the umap import
   (its only original purpose); colour-science imports only when
   `generate_colors=True`.
4. **Evidence-sized warmup**: 2 embedding predicts instead of 64 (first
   predict triggers compile: ~0.02–0.5 s cold, then ~0.005 s), and a
   ~320-point UMAP warmup fit instead of 4250 (≈0.3 s vs 8.3 s; same code
   paths incl. numba JIT).
5. **Batch/resident API in-package**: `Diarizer.diarize_many(paths)` and
   `python -m senko.resident` / `senko-resident` console script — load
   once, stdin paths → JSON lines, honest `{"ready": true, "load_s": …}`
   handshake after `ensure_loaded()`, per-file errors don't kill the
   worker.

## Before / after (fresh processes, this machine)

Warm caches (after the first-ever compile; see caveat below). Stock =
bench venv senko 0.1.0; new = fresh venv built from this clone (deps
pinned to the stock venv's versions: numpy 2.4.6, sklearn 1.9.0,
umap-learn 0.5.12, numba 0.66.0, coremltools 9.0).

| Metric | Stock before | After | |
| --- | --- | --- | --- |
| `import senko` | 0.43 s | **0.05 s** | median of 3–5 |
| `Diarizer(warmup=False)` construct | 5.24 s | **0.06 s** | lazy; load moves to first diarize |
| first diarize, s03e01 clip (warmup=False) | 0.14 s | 1.05 s | includes lazy load (coremltools import + cached load) |
| **cold single-file total** (import+construct+first diarize) | **~5.8 s** | **~1.2 s** | ~4.8× faster |
| `Diarizer(warmup=True)` construct | 14.3 s | **1.7 s** | steady median; see caveat |
| steady-state diarize (s03e01) | 0.095 s | 0.093 s | unchanged |
| resident startup (`load_s` to ready) | ~5.6 s (bench resident) | **0.82 s** | in-package resident |

Caveats, honestly:

- **First-ever run on a machine** still pays one-off costs: compile_model
  0.2 s + first `CompiledMLModel` load **4.18 s** (OS CoreML runtime
  compile; measured 5.21 s for the whole first `ensure_loaded()` incl.
  coremltools import). A *differently compiled* copy of the same model
  also pays 4.18 s again (verified with a second compile), which is why
  the cache must be deterministic — it is (content-keyed, compiled
  once). The cache converts a per-process 4.3 s recompile into a
  per-machine one-off; it does not make the very first load free.
- First `warmup=True` run after a numba-version change pays one-off
  UMAP JIT compile (~7 s measured once); subsequent runs 1.6–1.7 s.
  Same class of cost as stock's existing numba cache.
- Under heavy machine load all numbers inflate (stock construct was
  measured at 28 s on a busy Mac mini in the bench repo); the removed
  per-process compile work still wins, proportionally less.

## Correctness

- **Clone-vs-clone (the clean test for this patch):** payloads
  (raw+merged segments, VAD, speaker counts, centroids) on
  `s03e01/clip-01.wav` and the synthetic clip are **identical** between
  stock code and patched code in the same venv — all 5 patched runs
  (warmup on/off) byte-identical to the clone-stock baseline.
- **Patched vs stock venv (senko 0.1.0):** merged segments, speaker
  counts, VAD and centroids identical on both clips. `raw_segments`
  differ in 3 segment ends on s03e01 — traced to upstream commit
  `1bcb090` ("Fix raw segment mutation during merging", present in this
  clone, **absent** in the bench stock-venv build; verified by diff).
  Pre-existing, not caused by this patch.
- **Compiled vs package model:** `CompiledMLModel` predictions are
  bit-identical to `MLModel(.mlpackage)` on the same input
  (max abs diff 0.0).
- **Long-audio UMAP path** (≥1200 s, synthetic looped clip): runs fine.
  Its output is run-to-run nondeterministic in stock itself (two stock
  runs shared only 543/657 identical segment entries; UMAP has no
  `random_state` by design) — unchanged by this patch, which only moves
  imports.
- Smoked OK: `generate_colors=True`, `diarize_many`, `diarize_samples`,
  resident ok/error paths, `SENKO_DISABLE_COREML_CACHE=1` fallback
  (loads via stock `MLModel`, correct output).
- **Not exercised here:** CUDA/torch and Linux-CPU paths (this is a
  macOS/CoreML machine; the torch load/warmup code was transcribed
  faithfully into the lazy loader but not run). Review those paths
  before merging for non-macOS.

## Addendum: pre-compiled saved state shipped in the package (commit `21ba67e`)

Question asked after the first report: can compiling be saved state we
load, instead of something done live? Yes — two flavours now exist:

1. Per-machine cache (above): compiled once per machine, saved under
   `~/.cache/senko/coreml/`, loaded after.
2. Shipped pre-compiled copy (this addendum): `compile_model` run once
   here; the resulting 14 MB `models/camplusplus_batch16-<key>.mlmodelc`
   is committed in the package (same pattern as the already-shipped VAD
   `.mlmodelc`; CMake installs the whole `models/` dir into the wheel).
   The loader prefers it, guarded by the content hash in its name:
   `<key>` is the SHA-256 prefix of the `.mlpackage` on disk, so after a
   model change the shipped copy simply misses and the per-machine
   cache / stock fallbacks take over. Regeneration command is in
   `models/README.md`.

Measured (fresh processes): compile once 0.20 s; first load of the
saved artifact with a cold OS CoreML cache **4.19 s**, warm **0.10 s**;
predictions bit-identical to the `.mlpackage` load (max diff 0.0).
Fallbacks verified by removal tests: shipped copy present → used (no
per-machine cache created); shipped copy removed → per-machine
compile-cache path used, correct output. Warm timings and payloads
unchanged after this commit (construct 0.06 s lazy / 1.9 s warmup=True;
payloads identical to the pre-addendum patched runs).

Honest limit: the ~4.2 s first-load runtime compile is per artifact
per machine — Apple's runtime compiles the saved model for the device
on first use and caches that itself. No shipped file can skip it; a
*differently compiled* copy of the same model pays it again (verified).
Shipping saves the 0.2 s live-compile step and makes first runs
deterministic; it does not change warm behaviour.

UMAP clarification: UMAP (umap-learn) is only called by the
UMAP+HDBSCAN clustering branch for audio ≥1200 s (20 min). Short clips
take the spectral branch and never call it, so with lazy imports the
library (and its numba JIT) is never loaded for them — except that
`warmup=True` deliberately loads it at construction for a 320-point
warmup fit, so a first long-audio call is fast. `warmup=False` (bench
resident, batch CLI) never touches UMAP on short audio.

## Addendum 2: Swift embeddings loader (commit `af55085`)

The remaining ~0.7 s `import coremltools` per process is now avoided on
macOS. A new Swift bridge (`senko/embeddings_coreml/`,
`libembeddings_coreml.dylib`, built by CMake exactly like the VAD
bridge) loads a compiled `.mlmodelc` and runs batched prediction over
a small C ABI; `senko/embeddings_coreml.py` wraps it in a
coremltools-compatible `predict({"input_features": …})` surface. The
cache key reads the coremltools version via `importlib.metadata`
(value unchanged — shipped artifact name still matches, verified), so
the whole Swift path runs with coremltools never imported.

Preference order is now: Swift+shipped artifact → Swift+per-machine
cache → coremltools `CompiledMLModel` → stock `MLModel`.
`SENKO_DISABLE_SWIFT_EMBEDDINGS=1` skips the bridge.

Measured (M1, fresh processes): `ensure_loaded()` 0.14 s total with
`coremltools` absent from `sys.modules`; resident ready `load_s`
0.82 s → **0.14 s**; cold single-file total ~1.2 s → **~0.9 s**
(first diarize 1.03 s → 0.80 s median). Honest sizing: the net saving
is ~0.25 s, not the full 0.7 s standalone coremltools import — the
first CoreML-framework touch in a process (dyld + framework init,
~0.5 s when embeddings is the first touch) lands somewhere regardless;
in the Diarizer flow the VAD bridge touches CoreML first at
construction, after which the embeddings Swift load is ~0.1 s.
Fallbacks verified by type: `SENKO_DISABLE_SWIFT_EMBEDDINGS=1` →
`CompiledMLModel` (correct output); `SENKO_DISABLE_COREML_CACHE=1` →
stock `MLModel`. Swift predictions bit-identical to coremltools and
stock (max diff 0.0); diarization payloads identical to the
pre-Swift patched runs on both bench clips (4 runs, warmup on/off).

## Remaining bottlenecks / next avenues

- First-ever per-machine CoreML runtime compile (~4.2 s) remains, for
  the reason in the addendum. It is now a once-per-machine cost either
  way (shipped artifact + OS cache).
- First spectral diarize pays the sklearn import (~0.6 s) once; short
  clips still need KMeans, so this only moved from construct to first
  use. (A numpy-only KMeans could remove it, but risks changing
  clustering numerics — not attempted.)
- `warmup=True` construct is now dominated by the UMAP warmup import +
  fit (~1.6 s). That is deliberate (first long-audio call stays fast);
  batch/resident callers should use `warmup=False` + `ensure_loaded()`.
- Building the clone fresh (new venv, new numba version) pays one-off
  numba JIT caches (~10–60 s first construct observed while pinning
  dep versions). Pinning deps avoids most of it; the lazy imports mean
  short-clip users now skip the umap part entirely.

Probe scripts used for the numbers above were kept local under
`.bench-probes/` (not committed): `profile_steps.py` (per-step timings),
`probe_mlmodelc.py` (compile/load/equivalence), `probe_warmup.py`
(warmup halves), `bench_dump.py` (fresh-process import/construct/first/
steady + payload dumps). Machine guard was GO before heavy runs; one
heavy job at a time.

## Reconciliation addendum (Server Mac mini thread, 2026-12-11)

This file is the Admin MacBook Air record (branch `bench/load-times`).
The Server thread reached the same profile independently and took the
mechanisms further; both branches were reconciled into one line of work
(Server `perf/cold-load`, pushed to the JavaGT fork). Where they differ:

- Compile cache (this file) vs build-time compile: the reconciled tree
  generates `camplusplus_batch16.mlmodelc` during the wheel build (CMake)
  and requires it in Apple wheels, instead of a runtime content-keyed
  cache dir. A Swift `MLModel.compileModel(at:)` fallback covers source
  installs without the compiled artifact. The committed hash-named
  `.mlmodelc` binary from `21ba67e` was not carried over (generated now).
- Embeddings bridge: reconciled tree keeps the bridge inside
  `vad_lib.swift` (`senko/embed_coreml.py`, pooled buffers,
  `predict_into`) rather than a separate `libembeddings_coreml` library.
- Warmup: 1 predict (not 2); the UMAP dummy warmup is lazy on first
  long-audio use in the reconciled tree.
- Resident worker and `diarize_many` from this branch were kept (adapted
  to the reconciled `_ensure_loaded`).

Consolidated current documentation: `PERFORMANCE.md`. Research docs from
the Admin sprint (Leiden/high-dim clustering, datasets, GPU clustering,
ground-truth experiments, UMAP notes) are at the repo root.
