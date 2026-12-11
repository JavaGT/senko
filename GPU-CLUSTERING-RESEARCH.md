# Running Senko's clustering math faster: GPU, Neural Engine, or more CPU cores?

Date: 2026-12-11 (sources checked this date unless dated otherwise).
Companions: `UMAP-RESEARCH.md` (what replaces UMAP+HDBSCAN) and
`HIGH-DIM-CLUSTERING-RESEARCH.md` (how to cluster in 192 dims). Those two are
not repeated here. This report answers only: *given the clustering stage's
math — cosine distances / kNN graph at N≈1k–10k, dim 192 — does any hardware
besides the CPU help on this M1 MacBook Air?*
Scope: research only. No code changed, nothing installed, no heavy benchmarks
(tiny local probes only, §1 and Sources).

## Bottom line

1. **Stay on the CPU. Thread the kNN build, nothing else.** The distance math
   is already fast and already multi-threaded for free: on this machine,
   NumPy's Apple Accelerate BLAS computes the full N=10,000 cosine matrix
   (38 GFLOP, 400 MB) in **200 ms**, and N=4,250 in **24 ms** (measured,
   section 1). The expensive parts of today's 8 s stage are UMAP's iterative
   layout and its numba JIT — not distances. Remove UMAP (sibling reports)
   and the "acceleration" question mostly evaporates.
2. **The GPU can shave at most ~0.9 s (realistically ~0.5 s), and only at N=10,000.** Roofline
   arithmetic (section 1) puts an ideal Metal matmul+top-k at ~0.1–0.2 s
   there, vs ~0.6–1.1 s for CPU matmul+selection — a real but small saving on
   one op, bought with a 139 MB torch wheel or a macOS-14+ MLX dependency,
   kernel-launch and sync overheads at small N, and tie-breaking differences.
   At N=1,000–4,250 the saving is milliseconds. No maintained Metal library
   does the graph steps (Leiden, HDBSCAN's MST) at all.
3. **The Neural Engine is a dead end for clustering — bluntly, no.** ANE runs
   only pre-compiled, fixed-shape neural-network graphs. Clustering needs
   data-dependent loops (label propagation, MST, eigensolve) that ANE cannot
   express, and the one step it could express (matmul) is the step that
   already takes 1–200 ms on CPU. Senko's ANE/CoreML path already earns its
   keep upstream, extracting embeddings; it has nothing to add here.

**One-line verdict: GPU/ANE not worth it at N≤10,000 — stay CPU, use chunked
Accelerate matmul (or faiss-cpu) for exact kNN, and spend the effort on
removing UMAP instead.**

## 1. The arithmetic first: how big is the work, really?

All numbers below are for fp32 cosine-matrix work, X is N×192, rows
normalised, similarity = X·Xᵀ. FLOPs counted as 2·N²·192 (a multiply-add is
2 FLOPs; a smart implementation exploiting symmetry does half, BLAS SGEMM
computes all of it).

| N | Matrix entries | FLOPs (full SGEMM) | Matrix size (fp32) | Measured X·Xᵀ here (Accelerate, best of 3) |
|---|---|---|---|---|
| 1,000 | 1.0 M | 0.38 GFLOP | 4 MB | **1 ms** |
| 4,250 | 18.1 M | 6.9 GFLOP | 72 MB | **24 ms** |
| 10,000 | 100 M | 38.4 GFLOP | 400 MB | **200 ms** (192 GFLOP/s effective) |

Local probe, 2026-12-11, this M1, Senko `.venv-bench` NumPy (Accelerate
BLAS): the same matmul with `threadpoolctl` limits of 1, 4, or "all" took
identical times — **threadpoolctl does not control Apple's Accelerate here,
and Accelerate already threads on its own** (single-P-core fp32 peak is
roughly 60–90 GFLOP/s, so 192 GFLOP/s effective means multiple cores were
used; exact thread count is Apple's business, not exposed).

The selection step costs more than the matmul if done naively:
`argpartition` top-40 over the full 10,000×10,000 matrix took **885 ms**
(single-threaded NumPy, one run). Two CPU fixes, both trivial:

- **Chunk the rows** (e.g. 1,024 rows at a time = 41 MB blocks): same FLOPs,
  far better cache behaviour, peak distance memory ~41 MB instead of 400 MB+
  on an 8 GB machine.
- **Fuse selection into the matmul**: faiss-cpu `IndexFlatIP` computes
  per-query similarities in SIMD and keeps only the top-k, never
  materialising the matrix (expected ~0.1–0.3 s at N=10,000 with OpenMP;
  estimate — faiss is not installed here, prototype would measure it).

GPU roofline, honestly labelled: the M1's 8-core GPU is ~1,024 fp32 lanes ×
~1.28 GHz × FMA×2 ≈ **2.6 TFLOP/s theoretical peak** (derived, not
Apple-published, not measured — flag marketing bases like this). At a
realistic 20–40% of peak for a skinny-K (K=192) matmul, 38.4 GFLOP takes
~40–75 ms; a top-k pass over 400 MB of results is bandwidth work (M1 unified
memory ≈68 GB/s → ≥6 ms/pass ideal, tens of ms real); add kernel-launch,
Python-call and CPU-sync overhead (~5–50 ms for a small op chain). Total
optimistic GPU kNN build at N=10,000: **~0.1–0.2 s**. At N=4,250 the CPU
matmul is 24 ms and the whole CPU kNN build is well under 0.2 s — launch
overhead eats the GPU's advantage. There is no PCIe copy penalty (unified
memory, GPU shares the 8 GB), but there is also no copy *advantage* to win:
the CPU already reads the same memory at the same bandwidth.

For scale: today's stage costs ~8 s at N=4,250 (parent-thread real-data
measurement, UMAP-RESEARCH §2), of which imports/JIT and UMAP's layout
optimisation are the bulk. The sibling reports' replacement path (sklearn
raw HDBSCAN measured 0.3 s at N=4,250; AHC 1.5 s) totals ~1–2 s including
kNN. Speeding a 0.2 s op to 0.1 s does not move any budget that matters.

## 2. What the clustering pipeline actually needs, op by op

| Op | Shape at N=10k, d=192 | CPU fit | GPU/ANE fit |
|---|---|---|---|
| Cosine Gram X·Xᵀ | 38 GFLOP, 400 MB out | Excellent — Accelerate SGEMM, measured 200 ms | Fine (Metal matmul), saving ≤~0.15 s |
| Top-k per row (k≈15–40) | 100 M values → 400k neighbours | Good — chunked `argpartition`, or fused in faiss | Fine (Metal topk), tens of ms |
| Symmetrise kNN graph | ≤300k edges | Trivial, sparse CPU ops | Pointless — launch overhead > work |
| Leiden/Louvain label moves | Iterations over ≤300k edges, data-dependent stopping | Ideal — sequential C++ graph code (igraph/leidenalg) | **No maintained Metal implementation exists** |
| HDBSCAN core distances + MST (Borůvka/Prim) | Graph scan, heap/union-find | Fine — sklearn's Cython, 0.3 s measured at N=4,250 (raw) | GPU ports are CUDA-only (cuML) |
| Spectral eigensolve (short-audio path today) | Dense `eigh` on N×N, O(N³) ≈ 10¹² FLOP at N=10k | Accelerate LAPACK; painful *only* if run dense at 10k | The one op where a GPU could matter — but no verified Metal dense-eigensolver win (MPS/MLX LAPACK coverage is partial/CPU-routed; verify in any prototype), and the long-audio path does not use spectral at all |

Reading of the table: the two ops that dominate *today's* cost (UMAP layout,
graph labelling) are the two worst fits for a GPU. The ops GPUs fit (dense
matmul) are already cheap. That asymmetry is the whole answer.

## 3. Options table

Speedups are for the **kNN-build step only**, vs the measured CPU baseline
(chunked/full Accelerate matmul + selection), warm process, this M1.
"Est." = arithmetic estimate, not measured (nothing was installed).

| Option | Runs where | N=1,000 | N=10,000 | Determinism (see §6) | Packaging / licence / maturity | Verdict |
|---|---|---|---|---|---|---|
| **Chunked NumPy matmul + argpartition** (zero new deps) | CPU, Accelerate threads | 1 ms matmul; total ~ms | ~0.6–1.1 s (885 ms selection measured full-matrix; chunking helps locality) | Repeatable; ties by index | Already a dependency. Packaging cost: none | **Do this / keep this.** The baseline everything else must beat |
| **faiss-cpu `IndexFlatIP`** exact search | CPU, OpenMP threads, SIMD | ~ms (thread-pool overhead may exceed NumPy at 1k) | Est. 0.1–0.3 s, no 400 MB matrix | Exact; per-query deterministic; ties by index | MIT; 5.7 MB `macosx_15_0_arm64` abi3 wheel (PyPI, 2026-12-11) — **macOS 15+ gate**; mature (Meta) | Best CPU option if kNN build ever shows in profiles. Verify wheel signing under Senko's notarisation |
| **sklearn `NearestNeighbors`** (brute, cosine) | CPU; BLAS + optional joblib `n_jobs` | ms-class | Similar to NumPy path; `n_jobs` adds spawn/pickle overhead — usually *slower* than plain BLAS threading here | Exact, deterministic | Already a dependency (BSD-3) | Fine, but adds nothing over chunked NumPy for this shape |
| **hnswlib** approximate NN | CPU C++, OpenMP parallel build | ms-class | Est. similar or faster than exact, approximate | **Not repeatable in detail**: parallel graph build races → neighbour sets can differ run to run | Apache-2.0; 0.8.0 (2023-12-03), **stale, sdist-only** — compiles inside scikit-build, no wheels | Unneeded: exact search is already fast at 10k. Approximation buys risk, not time |
| **pynndescent** NN-descent | CPU, numba `prange` threads | Fast warm; JIT first-call cost | Similar | Parallel updates → approximate sets can vary with thread count | BSD-2, pure wheel, **already installed** (umap transitive) — but keeps the numba JIT pain measured in UMAP-RESEARCH (28.1 s first fit) | Zero packaging cost, wrong direction: re-couples the stage to numba |
| **PyTorch MPS** (matmul + topk on GPU) | Apple GPU via Metal/MPSGraph | Launch/sync overhead ≥ total CPU work (~ms) | Est. 0.1–0.2 s → ~3–5× on this one op, ≤0.9 s saved | Matmul/topk repeatable for fixed shape expected; **tie order implementation-defined**; unverified locally | BSD-family multi-licence; macOS arm64 cp313 wheel **138.6 MB** (PyPI 2026-12-11); needs macOS 12.3+ (PyTorch v2.8.0 docs source); very mature — but import is slow, keep lazy | Falsifiable in half a day (§7) but predicted to fail the absolute-saving bar. Only sane if torch lands on macOS for other reasons — today Senko's darwin deps are coremltools-only, no torch |
| **MLX** (matmul + topk on GPU) | Apple GPU via Metal, unified memory | As MPS: overhead-bound | Est. similar to MPS | Same tie caveats as MPS | MIT; Apple-maintained, active (0.32.5, 2026-11-25); ~6 MB/wheel but wheels tagged `macosx_14_0_arm64`+ — **drops macOS ≤13 users**; macOS/iOS only, no Windows/Linux wheel | Smallest honest GPU test vehicle (§7). Still buys ≤~0.5 s at max N |
| **Hand-rolled Metal / MPSGraph** (own Swift/C++ kernels) | Apple GPU | Overhead-bound | Could match MLX eventually | Whatever you implement | Senko already ships Swift dylibs, so a home exists — but weeks of kernel work + upkeep for ≤0.5 s | Dead end (§9) |
| **Neural Engine via CoreML** | ANE (compiler's choice per op) | Compile cost ≫ work | Matmul-only ceiling, and see §5 | fp16-path rounding can flip ties | coremltools already a darwin dep; fixed-shape compiled models per N-bucket | **No** (§5) |
| **cuML / faiss-gpu / JAX** | CUDA GPU / JAX CPU-on-macOS | — | — | — | CUDA-only or CPU-only on Apple silicon (§4) | Inapplicable on this machine (§4) |

## 4. Cross-platform GPU libraries: what does not apply here, and why

- **cuML / RAPIDS** (GPU HDBSCAN, Louvain/Leiden, UMAP): Linux x86_64/aarch64
  + NVIDIA CUDA only — RAPIDS install docs list Linux platforms, no macOS
  (checked 2026-12-11). Senko already carries `cuml-cu12` in its optional
  `nvidia` extras for non-Mac installs (pyproject.toml), so a CUDA-rig future
  has a home; on Apple silicon it cannot run at all.
- **faiss-gpu**: same story — CUDA builds for Linux/Windows. The macOS story
  is faiss-cpu (above).
- **JAX**: current `jaxlib` macOS Apple-silicon wheels are **CPU-only**
  (JAX installation docs, checked 2026-12-11: "macOS, Apple ARM-based" under
  CPU wheels; Apple GPU listed as experimental via a separate plugin). An
  experimental Metal backend exists upstream but is not a production base
  for a shipped package, and JAX ships no clustering graph algorithms anyway.
- **GPU UMAP** (cuML, torchdr): already set aside in UMAP-RESEARCH §6 —
  wrong target. Repeat only to close the loop: nothing about MPS changes
  that verdict for *this* stage.

## 5. Neural Engine reality check — blunt answer: no

What ANE actually is (primary sources): Core ML executes **pre-compiled,
fixed-shape** model graphs and picks CPU/GPU/Neural Engine per operation
(coreMLtools README: "leveraging the CPU, GPU, and Neural Engine"; Apple's
`MLModelConfiguration.computeUnits` lets the system route ops it can place).
There is no direct ANE API from Python; MLX and PyTorch-MPS never touch ANE
(MLX runs on "any Apple platform that supports Metal" with CPU or GPU
devices — mlx-framework.org, checked 2026-12-11).

Checked against Senko's installed coremltools 9.0 MIL dialect (local files,
2026-12-11): `matmul`/`linear`, `gather`/`scatter`, and a `topk` op **do
exist** (iOS16/17 dialects), so a fixed-N cosine-topk graph is *expressible*
as a static CoreML program. But:

1. **Expressible ≠ placed on ANE.** The compiler routes each op to hardware
   that supports it; unsupported ops silently fall back to CPU/GPU. There is
   no guarantee — and no public support matrix promising — that a 10,000-row
   topk lands on ANE at all.
2. **The rest of clustering is not expressible.** No eigensolver op exists in
   the checked dialects; no data-dependent loop construct was found.
   Leiden's move-until-converged and Borůvka's rounds are exactly the
   control flow ANE graphs cannot have. You would unroll a fixed iteration
   count and hope — for a sequential algorithm on 300k edges that the CPU
   finishes in milliseconds.
3. **Precision.** ANE paths favour fp16/int8 (Apple's "11 trillion
   operations/sec" for M1's Neural Engine is an int8 marketing peak — flag:
   not fp32 throughput, not clustering throughput). Cosine values near ties
   are precisely where labels flip; fp16 rounding manufactures ties.
4. **Shape lock-in.** A compiled model is built for one N. Senko would need
   per-bucket models (1k / 4k / 10k / …) and compile-cache management on top
   of the existing embedding-model cache — to replace a matmul that takes
   **1 ms at N=1,000 and 200 ms at N=10,000** on CPU. Compile time alone
   exceeds the lifetime saving.

Verdict: ANE correctly runs Senko's embedding extraction (fixed-shape neural
net — its home turf). For clustering math it is a dead end.

## 6. Determinism: what actually varies, and whether it matters

Three different things get called "deterministic". Only one matters here.

- **Bit-identical matmul results:** Accelerate/MPS/MLX matmul tile reductions
  in a fixed order for fixed shape+threading, so reruns on the same
  machine/library version repeat exactly. Change thread count, library, or
  chip (P-core vs E-core scheduling of *your* threads, not BLAS internals)
  and last-bit differences can appear. For speaker labels, ~1e-7 relative
  differences only matter at exact distance ties — which **do occur** in
  real audio (duplicate/near-duplicate segments). Tie-break by index (CPU
  exact paths) keeps those stable; GPU topk tie order is
  implementation-defined.
- **Bit-identical neighbour sets:** exact search (NumPy chunked, faiss
  `IndexFlatIP`, sklearn brute) is a pure function of input. Parallel
  *approximate* builders (hnswlib graph construction, pynndescent
  NN-descent, UMAP itself) update shared structures concurrently — neighbour
  sets can differ run to run even seeded, and labels for borderline points
  flip with them. This, not FLOPs, is the determinism risk in this design
  space. (Senko's current unseeded-UMAP pain in UMAP-RESEARCH §1 is this
  same phenomenon.)
- **Same partition every run:** the bar that matters. Label *numbers* are
  arbitrary permutations anyway. The engineering target is run-to-run
  partition identity (ARI = 1.0, or ≥0.99 allowing a tie flip), achieved by:
  exact kNN + seeded single-order graph labelling + pinned versions. GPU
  matmul does not threaten this bar; approximate parallel graph builders do,
  on CPU or GPU alike.

## 7. Recommendation and the one prototype worth running

**Recommendation: stay CPU.** Concretely, for the long-audio stage once the
sibling reports' algorithm swap lands:

1. Exact cosine kNN by **chunked rows** through NumPy/Accelerate (zero new
   dependencies, ~41 MB blocks, already threaded — measured §1). Switch to
   **faiss-cpu `IndexFlatIP`** only if a profile ever shows the kNN build
   above ~20% of stage time (MIT, 5.7 MB, OpenMP; mind the macOS-15 wheel
   gate and notarisation of its bundled OpenMP runtime).
2. Do **not** add torch (138.6 MB wheel, slow import, darwin currently
   torch-free by design) or MLX (macOS 14+ wheels) for this stage.
3. Do not use joblib to parallelise the matmul path: Accelerate already
   threads it, `threadpoolctl` limits don't reach Accelerate (measured),
   and loky workers would add spawn + pickle overhead and an
   oversubscription footgun (each worker's BLAS × 8 cores on 8 GB RAM) for
   nothing. If row-chunk *selection* ever needs threads, use
   `threadpool_limits(1)` inside workers — selection is NumPy/OpenMP, which
   threadpoolctl does reach.
4. Expect, honestly: 4 performance + 4 efficiency cores give at most ~5× a
   single P-core in perfectly parallel work (E-cores do roughly a quarter
   to a third of the vector throughput), so "8 cores = 8×" is marketing
   arithmetic. Accelerate already collects most of what exists (§1).

**GPU falsification prototype (only if a measured answer is demanded):**
op = exact cosine kNN build, nothing else. Library = **MLX** (smallest,
MIT, Apple-maintained; torch-MPS is the fallback arm only if torch ever
joins the macOS deps for other reasons). Call sequence: rows already
fp32-normalised on CPU → `mx.array` (unified memory, no copy) → per
1,024-row block `S = Xb @ X.T`, `mx.topk(S, 40)` → `.tolist()`/numpy sync →
compare against CPU chunked-NumPy neighbours on cached real embeddings.
Pass bar (all must hold, warm, this machine): ≥3× faster than the best CPU
arm at N=10,000 **and** ≥2× at N=4,250 **and** ≥2 s absolute saved at
N=10,000 **and** neighbour recall@40 = 1.0 vs exact CPU (ties excepted,
counted) **and** peak RSS ≤ CPU arm + 200 MB. Prediction, from §1: it fails
the absolute-saving bar (CPU kNN build ≈0.6–1.1 s at 10k leaves <1 s to
save). Half a day, timeboxed; a fail closes the GPU question at this scale
permanently. Revisit triggers: N ≥ ~100,000 per file (exact matrices stop
fitting RAM — ANN/GPU territory), or dense spectral `eigh` at N=10k becoming
a hard requirement (then test MLX/MPS eigensolvers specifically, expecting
CPU-LAPACK routing surprises).

## 8. Packaging notes for a scikit-build package that ships Swift dylibs

- **Senko today (verified in pyproject.toml):** darwin deps = coremltools,
  **no torch**; torch==2.8.0 + optional RAPIDS extras exist only off-darwin.
  Any MPS plan is therefore a *new* darwin dependency decision, not a flag
  flip. The package already bears signing/notarisation machinery for its
  Swift dylibs (and excludes `vad_coreml` from the wheel), so native
  libraries are not alien — but each addition (torch's many dylibs, faiss's
  libomp) re-opens that audit.
- **Wheels measured from PyPI metadata, 2026-12-11:** torch 2.15.0 cp313
  `macosx_14_0_arm64` = 138.6 MB (BSD-family licences); mlx 0.32.5 MIT,
  ~6 MB per `macosx_14_0_arm64` wheel; faiss-cpu 1.16.1 MIT, 5.7 MB
  `macosx_15_0_arm64` abi3; hnswlib 0.8.0 Apache-2.0, sdist-only (2023-12-03,
  stale); pynndescent 0.8.0 BSD-2 pure wheel (already present transitively).
- **OS floors are user-facing:** MLX wheels start at macOS 14, faiss-cpu's
  arm64 wheel at macOS 15, torch-MPS needs macOS 12.3+. Senko must decide
  its macOS floor before any of these is "free". Chunked NumPy has no floor
  beyond what Senko already requires.
- **Import cost discipline:** Senko already lazily imports umap/sklearn for
  exactly this reason (cluster_cpu.py comments). A GPU arm must follow the
  same lazy pattern — torch/MLX import at Diarizer construction would tax
  every short clip to speed up long ones.

## 9. Dead ends

- **Neural Engine / CoreML clustering graphs** — §5. Static graphs, no
  eigensolver, no data-dependent loops, per-op placement not guaranteed,
  fp16 tie flips, shape buckets — to replace a 1–200 ms CPU matmul.
- **Custom Metal kernels for Leiden/HDBSCAN-MST/topk** — nobody maintains
  them; writing them is weeks of work for ≤0.5 s at max N, with upkeep
  across macOS releases. MLX/PyTorch-MPS already wrap the primitives worth
  having (matmul, topk).
- **MPSGraph hand-rolled via own Swift bindings** — PyTorch-MPS and MLX are
  maintained wrappers over exactly this; own bindings buy nothing.
- **cuML / faiss-gpu / GPU-UMAP on Apple silicon** — CUDA-only (§4). Fine on
  Senko's optional NVIDIA extras; impossible here.
- **JAX on the Apple GPU** — macOS jaxlib is CPU-only today; Metal backend
  is experimental-plugin territory (§4).
- **Dense GPU eigensolve for the long-audio path** — solves a problem the
  long path doesn't have (spectral is the *short*-audio branch, at smaller
  N), and Metal LAPACK coverage is unverified (§2).
- **Approximate NN (hnswlib/pynndescent) "for speed"** — exact search at
  N≤10k is ≤~1 s worst case; approximation trades the stage's determinism
  story for savings nobody can see (§6).

## Sources

1. Senko repo (local, branch `bench/load-times`, read 2026-12-11):
   `pyproject.toml` (darwin = coremltools, no torch; `nvidia` extras carry
   cuml-cu12; scikit-build + Swift dylibs), `senko/cluster/cluster_cpu.py`
   (lazy umap/sklearn imports, unseeded-UMAP comment), `senko/diarizer.py`
   (1200 s spectral/UMAP gate, torch-thread handling off-darwin).
2. Local probes, this machine, 2026-12-11: `sysctl` — Apple M1, 4P+4E
   (perflevel0/1 physicalcpu = 4/4), 8 GB RAM, macOS 26.4. NumPy (Accelerate
   BLAS per `show_config`) fp32 X·Xᵀ timings: N=1,000 → 1 ms, N=4,250 →
   24 ms, N=10,000 → 200 ms; identical under threadpoolctl limits 1/4/all;
   full-matrix top-40 `argpartition` at N=10,000 → 885 ms. Env: Python
   3.13.13, scikit-learn 1.9.0, scipy 1.18.0, pynndescent 0.8.0, numba
   present; torch/mlx/faiss/hnswlib/leidenalg/networkx **absent**;
   coremltools 9.0 present.
3. PyPI metadata read live 2026-12-11: `torch` 2.15.0 (2026-10-28) cp313
   `macosx_14_0_arm64` wheel 138.6 MB, multi-licence (Apache-2.0 et al.);
   `mlx` 0.32.5 (2026-11-25) MIT, `macosx_14_0_arm64`+ wheels ~6 MB each;
   `faiss-cpu` 1.16.1 (2026-12-04) MIT, `macosx_15_0_arm64` abi3, 5.7 MB;
   `hnswlib` 0.8.0 (2023-12-03) sdist-only, no arm64 wheels;
   `pynndescent` 0.8.0 (2026-12-01) BSD-2 pure wheel; `jaxlib` 0.12.1
   macOS arm64 wheels exist (CPU build, per source 6).
4. PyTorch MPS backend docs, v2.8.0 source (`docs/source/notes/mps.rst`,
   raw GitHub, read 2026-12-11): MPS device maps graphs to MPSGraph +
   tuned MPS kernels; requires macOS 12.3+. (Live HTML docs page was not
   fetchable during research; op-coverage details beyond this are flagged
   "verify in prototype" wherever used.)
5. MLX: mlx-framework.org (checked 2026-12-11) — "MLX can be run on any
   Apple platform that supports Metal", devices are CPU or GPU; README
   (ml-explore/mlx) — unified-memory model, arrays in shared memory.
6. JAX installation docs (docs.jax.dev, checked 2026-12-11): jaxlib wheels
   for "macOS, Apple ARM-based" are listed under CPU-only installs; Apple
   GPU appears only as experimental.
7. RAPIDS installation docs (docs.rapids.ai/install, checked 2026-12-11):
   supported platforms are Linux distributions (glibc ≥2.28 era) — no macOS.
8. coremltools 9.0 (local install, inspected 2026-12-11):
   `converters/mil/mil/ops/defs/` — iOS16 `tensor_operation.py` defines
   `topk`; iOS17 `linear.py` defines `matmul`/`linear`, `scatter_gather.py`
   defines `gather*`/`scatter*`; no eigensolver op and no while-loop op
   found in the checked dialects. coremltools README (apple/coremltools):
   Core ML leverages "the CPU, GPU, and Neural Engine" for compiled models.
9. Apple M1 specifications (apple.com): 68 GB/s unified-memory bandwidth;
   16-core Neural Engine rated "11 trillion operations per second" —
   **marketing int8 peak, flagged as such; not used as an fp32/clustering
   throughput claim anywhere above.** The ~2.6 TFLOP/s GPU figure in §1 is
   derived from public core counts/clock, labelled derived, never measured.
10. `UMAP-RESEARCH.md` (sibling, same date): UMAP timings (seeded ≈2.4×
    slower; 28.1 s first-fit JIT vs 2.8 s warm at N=4,250; sklearn raw
    HDBSCAN 0.3 s, AHC 1.5 s at N=4,250), GPU-UMAP set-aside. Quoted, not
    repeated.
