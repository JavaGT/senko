# Clustering directly in high dimensions — replacing Senko's UMAP+HDBSCAN long-audio stage

Date: 2026-12-11. Sources checked on this date unless a date is given with a claim.
Companion to `UMAP-RESEARCH.md` (read first). That report's headline stands and is
not repeated here: graph clustering looks promising, the direct no-UMAP test is
unpublished, seeded UMAP costs ~2.5× time, and PaCMAP/TriMAP/openTSNE/NCVis have
no diarization evidence. This report goes one level deeper: how to build the
graph stage properly, how to pick the unknown speaker count without ground
truth, what the spherical and spectral options really offer, and what shipped
diarization stacks actually do in 2024–2026.

Scope and method: research only. No code changed, nothing installed, no heavy
benchmarks run. Sources are primary where possible (papers, official repos and
source code checked live on 2026-12-11, PyPI metadata). Claims I could not
verify are flagged rather than stated.

## Bottom line

1. **Prototype first: Leiden community detection directly on a cosine kNN
   graph, using scikit-network's BSD-licensed Leiden** (new finding — this
   removes the GPL blocker the earlier report flagged for igraph/leidenalg).
   Pick the resolution with a plateau-plus-stability rule (Section 3), biased
   slightly toward over-splitting, because Senko's existing cosine-merge step
   repairs over-splitting cheaply and nothing repairs merged speakers.
2. **Runner-up: upgrade Senko's own spectral stage instead of replacing it.**
   Senko already does p-pruned spectral clustering with eigengap counting for
   short audio. The 2025 SC-pNA paper and NeMo's shipped NME-SC show how to
   make that style choose its own pruning and speaker count with no tuning
   data. The scale fix is a sparse eigensolver, not a dense one.
3. **Watch, don't build yet: SphereVBx-PF** (Interspeech 2026, Brno/NTT team).
   A principled spherical replacement for VBx that needs no trained PLDA and
   matches VBx within 0.17 DER points on average. But no official Python code
   was found in DiariZen's main branch on 2026-12-11, so it is a
   write-it-yourself research prototype, not a library swap.

The one-line version of everything below: **unknown speaker count is the whole
problem.** Every method here either needs a threshold/resolution tuned on
development files (AHC, Leiden), picks the count from eigenvalue gaps
(spectral), or infers it from a Bayesian prior (VBx family, Bayesian
mixtures). Senko should choose based on which count-selection rule it trusts
least to fail silently on arbitrary user audio.

## 1. What is being replaced (confirmed in code)

- `senko/cluster/cluster_cpu.py`: `UmapHdbscan.__call__` runs UMAP
  (192→60 dims, cosine, `n_neighbors=40`, `min_dist=0.0`, no `random_state`)
  then HDBSCAN (`min_samples=20`), returning labels with `-1` for noise.
  `CommonClustering` then reassigns clusters under 4 points to the nearest
  major centroid and iteratively merges centroid pairs with cosine ≥ 0.875
  (`mer_cos`) [1].
- Config `senko/cluster/conf/umap_hdbscan.yaml`: `mer_cos=0.875`,
  `n_neighbors=40`, `n_components=60`, `min_cluster_size=10` [1].
- This path runs only on audio ≥20 min (`senko/diarizer.py`, per prior
  report): N ≈ 800–10,000 embeddings, dim 192, cosine geometry. Short audio
  uses `SpectralCluster`: cosine affinity, per-row p-pruning (drop the lowest
  98%… i.e. keep top `pval=0.02` fraction pattern copied from SpeechBrain),
  symmetrise, unnormalized Laplacian, dense `np.linalg.eigh`, eigengap count
  between 1 and 10 speakers, then seeded KMeans (`random_state=0`) [1].
- Senko is MIT-licensed (`LICENSE`, `pyproject.toml` checked 2026-12-11) [1].
  A GPL dependency is therefore a deliberate decision, not a default.

## 2. Technique table — methods that cluster the raw 192-dim points

| Method | How unknown k is chosen | Determinism | Speed evidence at N=1k–10k | Licence / packaging | Quality evidence (speaker data) |
|---|---|---|---|---|---|
| **Leiden/Louvain on cosine kNN graph** (no reduction) | Resolution γ controls count. No ground-truth-free rule is proven for speakers yet; workable rules: γ-sweep plateau + inter-seed stability, consensus clustering (Section 3.1) | Seeded in all three implementations checked: leidenalg `seed` kwarg (source-verified 2026-12-11), networkx `seed=`, scikit-network `random_state=` [9][10][11] | Graph is sparse (~k·N edges), so the graph step is seconds-class. leidenalg (C++) benchmarks on million-node graphs in Traag et al. 2019 [12]. networkx pure-Python Louvain at N=10k: **unmeasured — prototype must time it**. scikit-network has compiled cores + arm64 wheels; speed at this shape unmeasured [11] | **GPL-3.0-or-later**: leidenalg 0.12.0, igraph 1.0.0 (arm64 wheels exist) [11]. **BSD-3**: networkx 3.7 (pure Python), scikit-network 0.33.5 (compiled, arm64 wheels, Leiden class added Mar 2024) [11]. MIT but macosx_26_0 arm64 wheels only: NetworKit 11.3 — check deployment-target compatibility before trusting [11] | Indirect but real: Zheng & Suo prove graph> spectral/AHC on speaker embeddings *with* UMAP before the graph; no published DER for the raw-cosine form was found (prior report + arXiv search 2026-12-11) [2]. Follow-ups all add trained GNNs (Section 6) |
| **Spherical k-means** (cosine assignment, normalized-mean centroids) | External. k must be swept; choose by BIC on a vMF likelihood, gap/elbow, or split-and-merge. No speaker-proven rule found | Seeded init (`random_state`, `n_init`); deterministic given seed | Cheapest option: O(N·k·d) per iteration in numpy. Seconds at N=10k trivially | No new dependency: ~20 lines, or sklearn KMeans on unit-normalized rows (Euclidean ≈ cosine ranking on the sphere). BSD-3 via sklearn [10] | Baseline role only: Dubey et al. 2018 use cosine k-means as the baseline that vMF mixtures beat by up to 44% (PLTL) / 54% (AMI) relative [3]. No evidence it beats AHC/graph methods |
| **von Mises–Fisher mixtures (EM)** | BIC/AIC over component count, or Bayesian/DP variants that prune components. In practice people fix k from elsewhere | Deterministic given init (EM has no RNG) | EM needs Bessel-function ratios for κ at d=192 — numerically awkward and slow without care. The practical shortcut is cosine-only updates (= spherical k-means with soft weights) | **No clean packaged Python found.** PyPI `von-mises-fisher` is 0.0.1 with UNKNOWN licence (treat as placeholder); `spherical-scikit-learn` GitHub repo has no licence [11]. Research code only | Dubey, Sangwan & Hansen 2018: vMF mixture consistently better than cosine k-means on PLTL and AMI meeting data (oracle segmentation, i-vectors + PCA + length-normalization) [3]. Real but old extractors, small corpora |
| **Bayesian Gaussian mixture** (sklearn `BayesianGaussianMixture`) | Effective component count inferred: surplus components get ~zero weight under the Dirichlet-process prior | `random_state` seeded | Moderate. Use `covariance_type='diag'` or `'tied'`; full covariance at d=192 with many components is wasteful | No new dependency (sklearn already a Senko dep), BSD-3 [10] | Gaussian-on-the-sphere is an approximation (points constrained to sphere, model not). **No speaker-clustering numbers found in this search** — generic method, would need Senko-side validation before any trust |
| **Agglomerative (average linkage, cosine distance, threshold cut)** | Distance threshold tuned on development files. This is the known weak point: threshold transfer across recording conditions is poor | Fully deterministic (exact linkage, no RNG) | scipy/sklearn linkage: prior local probe 1.5 s at N=4250 [prior report]. Memory is the limit: condensed distance matrix at N=10,000 is ~50M doubles ≈ 400 MB; a naive dense cosine matrix doubles that. Chunk the cosine computation | No new dependency (scipy/sklearn), BSD-3 [10] | Production heritage everywhere (Section 4): pyannote ships it, 3D-Speaker's `AHCluster` is average-linkage with cosine threshold 0.4, BUT VBx uses it as initializer [5][6][7]. But Zheng & Suo measured the worst speaker-count accuracy of all methods tested [2], and Raghav & Sahidullah 2024 show optimal thresholds shift under domain mismatch [8] |
| **Auto-tuned spectral (NME-SC / SC-pNA)** on raw cosine affinity | Count from eigengap automatically; pruning parameter from the matrix itself: NME analysis (Park et al.) or per-row two-cluster split keeping top p% (SC-pNA). No development tuning needed — that is the point of both papers | Eigendecomposition deterministic up to sign (SpeechBrain flips signs deterministically [7]); final KMeans must be seeded (Senko already seeds it) | Dense `eigh` is O(N³): fine at Senko's current short-audio sizes, wrong at N=10,000. Fixes used in shipped code: sparse `eigsh` on a pruned/sparse affinity (SpeechBrain), and estimating parameters on a ≤512-point subsample (NeMo) [6][7] | Reimplementable on scipy alone (no new dep). SC-pNA reference code is MIT but built on SpeechBrain (Apache-2.0) [13]. NeMo's version is torch-based — transplant the technique, not the library [6] | Park et al. 2020 (IEEE SPL): comparable-or-better than dev-tuned methods hands-off; +17% relative speaker-error improvement on CALLHOME [14]. Raghav et al. SC-pNA (ICASSP 2025): beats existing auto-tuning approaches on DIHARD-III and is computationally cheaper (abstract claim; exact DERs not extracted) [15]. Caution: Raghav & Sahidullah 2024 show spectral count estimation degrades under domain mismatch [8] |
| **SphereVBx / SphereVBx-PF** (spherical VB clustering, 2026) | VBx-style: speaker priors + Fb regularization prune empty speakers, so the count emerges. PF variant needs **no trained backend at all** — "closely related to cosine scoring" (authors) | VB loop has no RNG; deterministic given the AHC-style initialization | Iterations over frames×speakers in numpy — cheap, same class as VBx | **No official Python found** in DiariZen main as of 2026-12-11 (checked live [6]). A Rust port with equation fixtures exists (speakrs, Apache-2.0) [16] — proof the equations are implementable, not a Python option | Primary table (arXiv HTML, checked 2026-12-11): average DER across 8 benchmarks 12.65 (Gaussian VBx baseline) → 12.52 (SphereVBx) → **12.48 (parameter-free PF)** in the EEND-VC setting [17]. Translation: the win is simplification (no PLDA training, no heuristic post-steps), not a large DER gain. Single paper, brand new — treat as promising, unproven |
| **HDBSCAN / OPTICS on raw 192-dim cosine** | Automatic (density hierarchy). No count knob, which is the attraction | Deterministic (exact algorithms) | Exact versions are O(N²) distance-bound. Prior synthetic probe: 0.3 s at N=4250 on easy well-separated data (sklearn) — that number says nothing about real overlapping embeddings [prior report] | sklearn HDBSCAN/OPTICS built in, BSD-3 [10]; `hdbscan` package BSD [prior report] | **No real-data speaker evidence found for the raw form.** Why it usually needs reduction first: Section 3.4 |
| **Correlation / pivot clustering** on thresholded cosine graph | Implicit: pairs above threshold = "same speaker" constraints; count emerges from components | Pivot algorithm deterministic if node order fixed; union-find trivially so | Fast on a sparse kNN graph | Nothing to depend on (hand-rolled), but also nothing proven | **No speaker-diarization evidence found**: arXiv search "correlation clustering" + speaker returned zero hits (2026-12-11). And plain connected components on a thresholded graph = single-linkage clustering, which chains through overlap/noise points — the classic failure [general knowledge, flagged as such] |
| **Supervised GNN graph clustering** (SHARC/E-SHARC, CD-GCN, OCDGALP) | Learned merge/stopping decisions from training data | Deterministic inference typically | Needs a trained model + torch-class runtime; several target GPU | Research repos, torch-based; wrong shape for Senko CPU-only single-file use | Real DER claims exist, e.g. OCDGALP reports 15.94% DER on DIHARD-III without oracle VAD (abstract, 2025) [18]; CD-GCN beats traditional clustering on DIHARD-III (ICASSP 2023) [19]; SHARC reports 53%/44% relative gains on AMI/VoxConverse (ICASSP 2023) [20]. All need training data Senko does not have for this stage. See dead ends |

### 3.1 Graph/community methods done properly (angle 1)

**Graph construction choices, in order of importance for Senko:**

1. **k (neighbors per point).** Senko's UMAP uses 40. For a direct graph,
   k ≈ 20–40 is the sane band at N=800–10,000: below ~15 the graph fragments
   into speaker shards; above ~60 distinct speakers start sharing edges.
   The exact-knob rule is in Section 5.
2. **Symmetrisation.** Union (edge if *either* point lists the other) keeps
   the graph connected and is the safe default. Mutual kNN (edge only if
   *both* list each other) prunes noise/hub edges but can orphan quiet
   speakers entirely — those points then form singletons, which Senko's
   minor-cluster filter reassigns anyway, so mutual is a legitimate dev arm,
   not the default.
3. **Edge weights.** Start with clipped cosine, `max(cos, 0)` — Senko
   embeddings of the same speaker usually sit at cos 0.3–0.8, different
   speakers near 0–0.3 (verify on cached dev embeddings, Section 7). Binary
   weights (edge = 1) are the robust alternative arm. Local-scaling weights
   (Zelnik-Manor & Perona's self-tuning: scale each point by its distance to
   its 7th neighbour, NeurIPS 2004 [21]) adapt to varying cluster density
   and are worth one dev arm if plain cosine underperforms.
4. **Pruning.** Remove self-loops; drop zero/negative weights. Always keep
   each point's single best edge so no point is silently orphaned by clipping
   (or deliberately allow orphans and let the minor filter absorb them —
   pick one behaviour and test it, don't drift into it).

**Resolution selection without ground truth** — the honest state of the art:
there is no speaker-proven automatic rule. The defensible toolkit, borrowed
from consensus-clustering practice (Monti et al. 2003; Lancichinetti &
Fortunato 2012, general references):

- **Plateau rule:** sweep γ; plot cluster count vs γ. Pick γ inside the
  longest flat stretch (count constant), not at a cliff edge.
- **Stability rule:** at candidate γ, run 3–5 different seeds (and/or 80%
  node subsamples). Accept γ only if pairwise ARI ≥ ~0.9; unstable γ means
  the graph has no real community structure at that resolution.
- **Consensus fallback:** if no γ is stable, build the co-association matrix
  (fraction of runs where each pair shares a cluster), threshold at ≥0.8,
  and re-cluster that consensus graph once. More code; only if needed.
- **Over-split bias (Senko-specific):** prefer the high-γ side of a plateau.
  Senko's `merge_by_cos(0.875)` step merges over-split fragments for free;
  nothing in the pipeline can split two merged speakers back apart. This
  asymmetry should drive the choice.

**Implementations checked live 2026-12-11:**

| Package | Licence | Wheels | Seed knob | Notes |
|---|---|---|---|---|
| leidenalg 0.12.0 + igraph 1.0.0 | GPL-3.0-or-later (both) | macOS arm64 ✓ | `find_partition(..., seed=)` verified in source [9][11] | Fastest, most proven (Traag et al. 2019 [12]). GPL is the blocker for an MIT project |
| networkx 3.7 `louvain_communities` | BSD-3 | py3-none-any ✓ | `seed=` verified in source [10] | Pure Python; Louvain only (no Leiden refinement). Speed at N=10k unmeasured — could be tens of seconds; prototype must time it |
| scikit-network 0.33.5 `Leiden`/`Louvain` | BSD (LICENSE file checked) | macOS arm64 ✓ | `random_state=` verified in source [11] | Compiled cores, scipy-sparse native, Leiden class since Mar 2024. **Resolution semantics differ by modularity type**: default is Dugué modularity; set `modularity='newman'` so γ values are comparable with networkx/leidenalg literature [11] |
| NetworKit 11.3 | MIT | macosx_26_0_arm64 only | Has PLM (parallel Louvain) | Wheel deployment-target risk for older macOS; C++ speed attractive if it installs |

**3D-Speaker lineage:** the paper Senko cites (Zheng & Suo, ICASSP 2022) put
UMAP *before* Leiden, and upstream 3D-Speaker still ships `UmapHdbscan`
exactly as Senko copied it (checked live, pushed 2025-12-08) [2][6]. Every
follow-up found (CD-GCN 2023, OCDGALP 2025, SHARC family) replaces plain
Leiden with a *trained* graph network — none publishes the plain
raw-cosine-graph Leiden DER. That gap is precisely what Senko's own benchmark
(Section 7) would close, one way or the other.

### 3.2 Spherical/directional clustering (angle 2)

The geometry argument is real: Senko embeddings are length-normalized points
on a sphere, trained with angular objectives, so a spherical model is the
honest fit and cosine scoring already beats Gaussian PLDA scoring for such
embeddings in common experience (stated plainly in SphereVBx's introduction
[17]). Three flavours, honestly graded:

- **Spherical k-means** — assign by best cosine, centroid = normalized mean
  (Dhillon & Modha, ICML 2001 [22]). Trivial to implement, deterministic with
  a seed, but k is entirely external and BIC-style selection on vMF
  likelihood is finicky at d=192. Role in Senko: a 30-line diagnostic arm,
  not a headline candidate.
- **vMF mixtures by EM** (Banerjee et al., JMLR 2005 [23]) — soft spherical
  k-means with per-cluster concentration κ. The speaker evidence is Dubey
  et al. 2018 (above). The blocker is packaging: no licensed, maintained
  Python implementation was found, and κ estimation via Bessel ratios at
  d=192 is where hand-rolled versions go to die.
- **Bayesian spherical models** — the modern form is SphereVBx (Section 2
  table): VB inference over vMF mixtures with T-PSDA in place of Gaussian
  PLDA, speaker count pruned by priors like VBx. The parameter-free variant
  is the interesting one for Senko because it needs no training data matched
  to Senko's extractor — the exact blocker that makes classic VBx a project
  rather than a swap (prior report). But: single 2026 paper, EEND-VC context,
  no official Python found. **Phase-2 watch item**, with the Rust port's
  equation fixtures [16] as an implementation cross-check if Senko ever
  builds it.

sklearn's `BayesianGaussianMixture` deserves one honest line: it *does*
infer effective component count and is already a dependency, and people do
run Gaussian mixtures on normalized embeddings successfully. But it models
the sphere with Gaussians, and this search found no speaker numbers for it.
Validation burden is on Senko; rank it below the spherical-native options.

### 3.3 Hierarchical and linking methods in full dimension (angle 3)

Average-linkage AHC on cosine distance is the most-shipped clustering in this
entire survey (Section 4) — pyannote, 3D-Speaker, SpeechBrain and the BUT
VBx initializer all use some form of it. Its virtues for Senko: zero new
dependencies (scipy `linkage`/`fcluster` or sklearn), fully deterministic,
same minor-cluster reassignment pattern Senko already has. Its documented
vices: the distance threshold must be tuned per condition (Zheng & Suo:
worst count accuracy tested [2]; Raghav & Sahidullah: optimal parameters
shift under domain mismatch [8]), and memory grows as N².

Two-stage patterns worth copying *if* AHC or graph output needs cleanup —
both already exist in shipped code and both resemble Senko's existing
post-steps, which is reassuring:

- **pyannote AHC:** cut dendrogram at threshold → reassign small clusters to
  nearest large centroid → optional min/max-count forcing by walking the
  dendrogram from the threshold outward [5]. Senko's `filter_minor_cluster`
  is the same idea; pyannote's count-forcing is the extra trick if a future
  Senko caller ever supplies a speaker-count hint.
- **WeSpeaker PAHC:** over-cluster first (UMAP+HDBSCAN), then greedily merge
  cluster pairs by a summed-embedding cosine cost with a heap, then absorb
  minor clusters into their best major cluster [6]. Structurally this is
  Senko's `merge_by_cos` generalized from centroids to cluster sums. It
  validates Senko's existing merge step as a sound pattern, and its
  `merge_cutoff=0.3` on $\sum\cos$ cost is *not* directly comparable to
  Senko's centroid-cosine 0.875 — don't transplant the number, transplant
  the shape.

**Correlation/pivot clustering:** mathematically clean (threshold graph →
pivot/union-find components), and a thresholded-cosine connected-components
is exactly single-linkage AHC. No speaker evidence found, and single-linkage
chaining through overlap and noise segments is the textbook failure. Skip,
except as the mental model for why union-find on raw thresholds is not a
free lunch.

### 3.4 Density methods in high dimensions (angle 4)

Why HDBSCAN normally wants a reduction first, in one paragraph: in high
dimensions distances concentrate — the ratio between nearest and farthest
neighbour distances tends toward 1 (Beyer et al., ICDT 1999 [24]) — so the
local density contrasts HDBSCAN/OPTICS rely on shrink, and hubness (some
points appearing in very many neighbourhood lists, others in none) further
corrupts mutual-reachability distances. UMAP's 60-dim output restores
contrast; raw 192-dim cosine mostly does not. HDBSCAN on the raw points is
not *wrong* — Senko's prior synthetic probe clustered easy data perfectly —
but real speaker embeddings from overlapping, noisy segments are exactly
where concentration bites, and no published speaker numbers for the raw form
were found.

Credible high-dimensional fixes, briefly:

- **Shared-nearest-neighbour (SNN) similarity** (Jarvis 1973; Ertöz et al.
  2003): represent each point by its kNN set; similarity = overlap of sets.
  This is robust to hubness and is the basis of the graph weighting in
  single-cell toolkits. One-line Senko translation: weight kNN-graph edges
  by Jaccard overlap of neighbour sets instead of raw cosine. Worth one dev
  arm under the Leiden candidate (Section 5) — cheap to try, principled.
- **NN-descent** (Dong et al., KDD 2011): approximate kNN graph construction
  by local search instead of exact pairwise. Only matters if exact kNN at
  N=10k×192 becomes the bottleneck — a full cosine matmul is 100M scores,
  seconds in BLAS; probably unnecessary. Flagged so nobody reaches for it
  prematurely.
- **OPTICS** (Ankerst et al. 1999; sklearn has it): reachability ordering
  instead of HDBSCAN's condensed tree. Same high-dim disease, plus awkward
  parameters. No speaker evidence found. Skip.

### 3.5 Modern spectral variants (angle 5)

Only variants with speaker evidence at embedding scale are worth Senko's
time, and there are exactly two lineages:

1. **Self-tuning by local scaling** (Zelnik-Manor & Perona 2004 [21]):
   σᵢ = distance to 7th neighbour, affinity = exp(−d²/σᵢσⱼ). SpeechBrain's
   shipped spectral code includes a sigmaparameter and sparse `eigsh` [7];
   it is the ancestor of Senko's current short-audio spectral stage.
2. **Auto-tuning the pruning + count** (Park et al. 2020 NME-SC [14];
   Raghav et al. 2025 SC-pNA [15]): both remove the development-set tuning
   Senko would otherwise need. NeMo ships NME-SC in production code with a
   crucial scale trick — estimate p and speaker count on a subsample of
   ≤512 points, then cluster the full set [6]. SC-pNA's per-row two-cluster
   split (keep top p% from the high-similarity side) is simpler and needs no
   subsampling loop; its reference code is MIT [13].

Diffusion-map flavours (e.g. NeMo's `getMultiScaleCosAffinityMatrix` [6])
exist in shipped code but with no isolated quality numbers this search could
verify. Not recommended as a Senko bet.

The scale warning bears repeating: Senko's current `SpectralCluster` uses
dense `eigh`. At N=10,000 that is an O(N³) decomposition on an 800 MB matrix.
Any spectral route to the long-audio stage **must** switch to sparse
`scipy.sparse.linalg.eigsh` on a pruned affinity (SpeechBrain already does
exactly this [7]) — or it will not fit in the time/memory budget.

### 3.6 Speaker-specific methods beyond VBx/PLDA (angle 7)

The prior report covered VBx+PLDA properly; only deltas are noted here:

- **SphereVBx** (Section 3.2) is the one genuinely new speaker-specific
  method: VBx's inference with the Gaussian backend swapped for a spherical
  one, plus a parameter-free cosine-close variant. Its multi-stream results
  (MS-SphereVBx-PF average 12.48 vs VBx 12.65) are the primary numbers [17].
- **NME-style count estimation** is real and shipped (NeMo's NMESC [6],
  Park et al. [14]). A search for "NNME" in speaker clustering found no such
  method on arXiv (2026-12-11); if NNME was meant as something else, it did
  not surface in primary sources — flagged plainly.
- **Constrained assignment** is shipped in pyannote's VBx clustering:
  per-chunk Hungarian assignment so two speaker slots in the same chunk
  cannot take the same cluster (`constrained_argmax`, source-checked
  2026-12-11) [5]. This is a *cannot-link within chunk* constraint. Senko's
  stage receives one embedding per segment (no per-chunk speaker slots), so
  the direct transplant doesn't apply — noted to prevent a wasted port
  attempt. The transferable principle (use segment-adjacency/same-chunk
  structure as constraints) only pays off inside a VBx/HMM-style loop that
  models sequence order, which is SphereVBx territory.
- **Bayesian HMM predecessors / NNME-style learned scorers:** no published
  result beating generic methods on plain embeddings was found in this
  search beyond the VBx lineage already covered. Absence of evidence stated
  as such.

## 4. GitHub survey — what shipped diarization actually clusters with (2024–2026)

All entries checked live 2026-12-11 (pushed dates and licences from the
GitHub API; techniques from source code, lines noted).

| Project | Licence / activity | Clustering stage it ships | Technique in 1–2 lines, and why |
|---|---|---|---|
| [pyannote-audio](https://github.com/pyannote/pyannote-audio) | MIT; pushed 2026-12-03 | **VBx default** (`clustering="VBxClustering"`, threshold 0.6 / Fa 0.07 / Fb 0.8); AHC, KMeans, Oracle alternatives [5] | AHC = scipy `linkage` + `fcluster` at a cosine-distance threshold, small clusters reassigned to nearest large centroid, optional count forcing by walking the dendrogram. VBx adds constrained (Hungarian) assignment. Why: VBx has the best published DER-per-parameter; AHC remains the transparent fallback |
| [NeMo (NVIDIA-NeMo/Speech)](https://github.com/NVIDIA-NeMo/Speech) | Apache-2.0; pushed 2026-12-11 | **NMESC**: auto-tuned spectral clustering [6] | Normalized-maximum-eigengap analysis estimates pruning p-value *and* speaker count on a ≤512-point subsample, then spectral clustering at full size. Code recommends 30 KMeans restarts with majority vote "to see an improved result" — a documented speed/quality knob. Why: hands-off operation (no dev tuning) at production scale, GPU optional |
| [DiariZen (BUT)](https://github.com/BUTSpeechFIT/DiariZen) | MIT (repo); VBx.py file Apache-2.0; pushed 2026-08-04 | **VBx default**, AHC option (`ahc_threshold`, `ahc_criterion` config) [6] | Thin, clean numpy/scipy VBx with shipped PLDA dir. Why: BUT's own recipe lineage; the AHC arm exists for extractor-swapping experiments |
| [BUT VBx](https://github.com/BUTSpeechFIT/VBx) | Licence unspecified in repo metadata; pushed 2024-01-15 | VBx reference implementation | The upstream of DiariZen/pyannote VBx. Included for provenance; do not vendor code with unspecified licence |
| [3D-Speaker (ModelScope)](https://github.com/modelscope/3D-Speaker) | Apache-2.0; pushed 2025-12-08 | Spectral, **UMAP+HDBSCAN** (Senko's copy), AHC [6] | `AHCluster`: average-linkage on negative-cosine distances, cut at cos threshold 0.4, adapted from BUT VBx repo. Why AHC exists upstream: the VBx initializer needs it. Senko's long-audio path is this repo's recipe verbatim |
| [SpeechBrain](https://github.com/speechbrain/speechbrain) | Apache-2.0; pushed 2026-11-25 | Spectral variants + AHC in `integrations/alignment/diarization.py` [7] | `spectral_clustering_sb` uses sparse `eigsh`, local-scaling sigma, deterministic eigenvector sign flips. Why it matters to Senko: it is the scaling pattern (sparse eigensolver) Senko's dense-`eigh` spectral stage lacks |
| [WeSpeaker](https://github.com/wenet-e2e/wespeaker) | Apache-2.0; pushed 2026-12-11 | Spectral clusterer; CLI diarization uses **UMAP+HDBSCAN → PAHC merge** [6] | Spectral: p-pruned cosine affinity (p=0.01), eigengap count, KMeans with `n_init=10` and **`random_state=None` — nondeterministic**, flagged. UMAP path: n_neighbors=16, then heap-based probabilistic AHC merges (`merge_cutoff=0.3`) and absorbs minors. Why: two-stage coarse-to-fine was their accuracy/speed compromise on VoxConverse |
| [SC-pNA](https://github.com/nikhilraghav29/SC-pNA) | MIT; pushed 2025-09-22 | Self-tuning spectral (research code) [13] | Per-row two-cluster pruning → top-p% affinity → eigengap count. Built by modifying SpeechBrain's AMI recipe. Why Senko cares: MIT code that demonstrates the sparse-friendly version of Senko's existing stage |
| [speakrs](https://github.com/avencera/speakrs) | Apache-2.0 (Rust); pushed 2026-11-23 | VBx + **SphereVBx-PF** [16] | Rust diarizationclaiming pyannote-level accuracy; includes deterministic numerical fixtures generated from SphereVBx paper equations 5–8. Why Senko cares: independent implementation proving SphereVBx-PF is buildable from the paper alone |
| [huggingface/diarizers](https://github.com/huggingface/diarizers) | No licence stated; pushed 2024-06-14 | Wraps pyannote pipelines | Stale wrapper, not a clustering source. One line so nobody mines it for technique |

**Cross-survey pattern:** nobody shipped in 2024–2026 clusters long audio
with plain spectral-eigh, and nobody except 3D-Speaker/WeSpeaker lineages
uses UMAP+HDBSCAN. The field's centre of gravity is VBx (needs trained
PLDA) or auto-tuned spectral (needs no training). Senko's constraint —
no training data matched to its extractor — points at the spectral family
or at training-free graph/AHC methods. SphereVBx-PF is the only entrant
trying to close that gap from the VBx side.

## 5. Ranked shortlist to prototype in Senko

### #1 — Leiden directly on a cosine kNN graph (scikit-network, BSD)

Exact starting knobs (freeze after dev files, judge on test files):

- **Preprocessing:** L2-normalize rows (safe even if already normalized).
- **kNN:** sklearn `NearestNeighbors(metric='cosine')`, chunked or
  `algorithm='brute'` with matmul if memory is tight. k by N:
  **k=20 for N<1500; k=30 for 1500≤N<4000; k=40 for N≥4000**
  (top end matches Senko's current UMAP `n_neighbors=40`).
- **Graph:** symmetric union (edge if either direction lists it), weight =
  `max(cos, 0)`, self-loops removed. Keep each point's best edge even if
  clipping would zero it (cos of a true NN is virtually always >0).
  Dev arm B (only if plain fails): Jaccard/SNN edge weights (Section 3.4).
- **Solver:** `sknetwork.cluster.Leiden(resolution=γ, modularity='newman', random_state=42)`.
  The `modularity='newman'` setting matters: sknetwork's default is Dugué
  modularity, whose γ scale differs from networkx/leidenalg literature —
  do not carry γ numbers between implementations without it [11].
  Fallbacks in order: networkx `louvain_communities(resolution=γ, seed=42)`
  (BSD, pure Python — time it; if >30 s at N=10k, drop), then leidenalg
  (GPL — prototype-only speed reference unless Senko accepts GPL).
- **γ sweep (dev files only):** γ ∈ {0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0,
  1.5, 2.0}. **Selection rule:** pick the γ inside the longest plateau of
  constant cluster count where 3 seeds (42, 43, 44) agree at ARI ≥0.95;
  within a plateau, prefer the **higher-γ (more-split) side** — Senko's
  merge step repairs over-splitting, nothing repairs merged speakers.
  Freeze one γ for all test files. No per-file γ.
- **Post-steps (unchanged):** existing `filter_minor_cluster` (min size 4)
  then `merge_by_cos` at the current **0.875**. Only if dev results show the
  merge doing heavy lifting (cluster count drops ≥30% at merge), grid
  `mer_cos ∈ {0.85, 0.875, 0.90}` on dev files and freeze. Always report
  counts before/after merge so the merge's contribution is visible.
- **Determinism gate:** same seed twice must give ARI = 1.0 between runs;
  5-seed ARI reported in the benchmark (Section 7).

Why first: sparse and scalable at N=10k (no N² matrix anywhere), unknown-k
handled by γ with a Senko-specific safety asymmetry (merge step), seeded
determinism with no 2.5× penalty, BSD licence with arm64 wheels (new versus
the prior report), and it removes umap+numba+hdbscan from the long-audio
path entirely. Honest risk: no published raw-graph DER exists — the
benchmark below is designed to produce that evidence on Senko's own files
before any commitment.

### #2 — Auto-tuned spectral: upgrade Senko's existing SpectralCluster

Reuse what Senko has; fix scale and tuning:

- **Affinity:** cosine, per-row pruning. Start from Senko's current
  fixed-fraction pruning (keep top ~2% pattern, `pval=0.02`) as arm A;
  SC-pNA per-row two-cluster pruning as arm B [15].
- **Eigensolver:** `scipy.sparse.linalg.eigsh`, k = (max_speakers+2)
  eigenpairs, deterministic sign flips (copy SpeechBrain's pattern [7]).
  **Never dense `eigh` at N=10k.**
- **Count:** eigengap over eigenvalues 1…max_speakers (Senko already does
  this). If eigengap proves brittle on dev files, add NeMo's trick:
  estimate count/pruning on a 512-point subsample first [6].
- **Final clustering:** seeded KMeans on spectral embeddings or
  GMM-free spherical assignment; then Senko's unchanged minor-filter +
  `merge_by_cos(0.875)`.
- **Knobs to sweep on dev only:** pruning fraction {1%, 2%, 5%} or pNA;
  max_speakers cap {10 (current), 15}. Freeze, then judge.

Why second: zero new dependencies, consistent with Senko's short-audio
behaviour, count selection is automatic in both reference papers with real
CALLHOME/DIHARD-III evidence [14][15]. Honest risk: the 2024 robustness
study shows spectral tuning *and* count estimation shifting under domain
mismatch [8] — Senko's arbitrary user audio is all domain mismatch. The
dev/test split in Section 7 (different files, frozen knobs) is exactly the
test for this.

### #3 — AHC, average linkage, cosine threshold (zero-dependency safety arm)

- scipy `linkage(method='average', metric='cosine')` on a **chunk-computed**
  condensed matrix (never materialize dense N×N cosine at N=10k).
- Threshold sweep on dev: cosine-distance ∈ {0.45, 0.55, 0.65, 0.75}
  (for calibration: pyannote's VBx initializer cuts at 0.6; 3D-Speaker's
  AHC merges while avg cos ≥0.4 [5][6]). Freeze one threshold.
- Same post-steps. Determinism is free (no RNG anywhere).

Why third despite being the most shipped: the threshold-transfer failure is
documented twice independently [2][8], and N² memory at N=10k (~400 MB
condensed float64, before copies) is the worst packaging-free cost here.
It remains the arm to beat: if #1 and #2 don't beat it on Senko's files,
ship the simple thing.

### #4 — SphereVBx-PF (phase 2, research prototype — do not block on it)

Implement equations 5–8 from Pálka et al. [17], cross-check numeric fixtures
against speakrs' generated fixtures [16], initialize from AHC (#3 output),
loopProb/Fa/Fb starting values borrowed from VBx defaults (0.9 / 1.0 / 1.0
in DiariZen's VBx signature [6]). Trigger condition: #1–#3 all lose to the
UMAP baseline on DER, *or* DiariZen ships official SphereVBx code. Until
then it is a watch item: best principled fit to spherical embeddings, newest
and thinnest evidence (average gain 0.17 DER points over VBx [17]).

### #5 — Spherical k-means with BIC count sweep (diagnostic only)

Thirty lines, seeded, useful as a sanity floor ("can a dumb spherical
method already match the baseline?") in the benchmark. Not a ship candidate
on current evidence [3].

## 6. Dead ends to avoid

- **Trained GNN graph clustering** (SHARC/E-SHARC [20], CD-GCN [19],
  OCDGALP [18]): real DER numbers, wrong shape. Needs training corpora,
  torch-class runtime, and (for the overlap-aware variants) modelling Senko's
  stage doesn't do. Revisit only if Senko ever trains its own clustering
  model — a different project.
- **Scaling Senko's current dense-eigh spectral stage to long audio:**
  O(N³) time, ~800 MB affinity at N=10,000. The sparse-eigsh upgrade (#2)
  is the only acceptable form of this idea.
- **HDBSCAN/OPTICS on raw 192-dim points as the headline fix:** distance
  concentration and hubness (Section 3.4); prior synthetic success was on
  easy separated data. Acceptable only as a benchmark arm, not a bet.
- **Plain thresholded connected components / pivot clustering:** =
  single-linkage; chains through overlap/noise; zero speaker evidence found.
- **Hand-rolled vMF EM from unlicensed repos** (`von-mises-fisher` PyPI
  placeholder, unlicensed GitHub spherical-mixture repos [11]): Bessel
  numerics at d=192 plus licence risk. If spherical mixtures are ever
  wanted, SphereVBx-PF (#4) is the principled route.
- **GPL by default:** leidenalg/igraph are excellent implementations
  trapped behind GPL-3.0-or-later for an MIT project [11]. Prototype with
  them only as a speed reference; ship BSD (scikit-network/networkx) or
  nothing.
- **Per-file knob tuning:** every failure mode in Section 2's table is a
  tuning-transfer failure. Any arm whose knobs were picked on the test
  files has proven nothing. Dev/test split with frozen knobs (Section 7)
  is non-negotiable.
- **Viz-evidence methods** (prior report §6): unchanged verdict.

## 7. Benchmark protocol — Senko's own cached embeddings

Goal: one decisive comparison on long files, with knobs frozen before test
files are touched. Fail-safe: if no arm beats the bar, Senko keeps today's
UMAP path (optionally with the prior report's seeded-UMAP-0.6.0 upgrade).

**Data.** Reuse the embedding stage Senko already runs; dump once per file:
`embeddings float32 [N,192]` + reference segment speaker labels (from the
evaluation harness's RTTM/manual labels). Pick **4–6 files ≥1200 s**,
2–8 speakers, N spanning ~1k to the largest available (aim ≥6k to stress
memory). Split: **2 dev files** (knob selection) + **rest test** (judgement).
Cache to disk; every arm runs on identical cached arrays. No synthetic
clusters for quality verdicts.

**Arms** (identical `CommonClustering` post-steps after the stage, so only
the stage varies; report pre-merge counts too):

- **A. Baseline:** current UMAP+HDBSCAN as shipped (unseeded).
- **B. Leiden-direct:** Section 5 #1 exactly (sknetwork `Leiden`, Newman
  modularity, γ frozen from dev plateau rule).
- **C. Spectral auto-tuned:** Section 5 #2 (sparse `eigsh`, pruning and cap
  frozen from dev).
- **D. AHC:** Section 5 #3 (threshold frozen from dev).
- *(Phase 2 only if triggered: E = SphereVBx-PF per Section 5 #4.)*

**Metrics per file per arm:**

- DER via Senko's `evaluation/evaluate.py` harness [1] (segment-level);
  plus ARI/NMI of raw stage labels vs reference segment labels (clustering
  purity, DER-independent);
- speaker-count error |k − k\*| before and after `merge_by_cos`;
- wall time split import vs fit, cold process and warm process;
- peak memory (`/usr/bin/time -l`);
- **repeat stability across 5 runs:** seeded arms (B, C, D) run 5× with the
  arm's seed fixed (must be identical — ARI 1.0 gate) and 5× with seeds
  varied (report mean pairwise ARI + count variance). Baseline A runs 5×
  as-shipped unseeded: its variance is the problem statement, quantified.

**Pass bar (promote an arm over baseline):** DER within +0.5 absolute
points of A on at least 4 of 6 files (or ≥4 of the test files if fewer),
count error no worse than A, warm fit ≤3 s at N≈4250 and ≤15 s at the
largest N, peak RSS <1.5 GB at max N, same-seed repeat ARI = 1.0 and
varied-seed ARI ≥0.99. Knobs frozen from dev files only — an arm tuned on
test files is disqualified regardless of numbers.

**Hygiene:** one file/arm at a time, `nice`, ≤60 s timeout per run, results
appended to CSV after each file (a stop loses nothing), machine load checked
before each arm. Scratch-venv installs for arms B–D are part of the
*prototype* phase, not this research (nothing was installed for this report).

## 8. Evidence-quality notes

- Zheng & Suo [2] and all GNN DERs [18][19][20] use their own simulated or
  benchmark conditions with trained or oracle components; direction is
  credible, exact numbers are not transferable to Senko.
- Dubey et al. [3] use oracle segmentation and 2018-era i-vectors. It proves
  spherical modelling helps on speaker data; it does not promise Senko-scale
  gains over AHC.
- Park et al. [14] and SC-pNA [15] are the strongest unknown-k evidence, and
  the 2024 robustness paper [8] is the strongest warning against both. All
  four are honestly reported above; Senko's dev/test split adjudicates.
- SphereVBx [17] is a single 2026 paper in the EEND-VC setting; its PF
  variant's average advantage over Gaussian VBx is 0.17 DER points. Treat
  it as "VBx without the PLDA training project", not as a breakthrough.
- Licence/wheel facts are PyPI/GitHub metadata read 2026-12-11 [11].
  NetworKit's macosx_26_0 wheel tag is a deployment-target risk to verify
  on the actual target macOS before any use.
- "No evidence found" claims mean: arXiv API searches + GitHub code/repo
  searches + official docs, all on 2026-12-11. Absence in those sources is
  stated, not proof of universal absence.

## Sources

1. Senko code (local, branch `bench/load-times`, checked 2026-12-11):
   `senko/cluster/cluster_cpu.py` (`SpectralCluster`, `UmapHdbscan`,
   `CommonClustering`), `senko/cluster/conf/umap_hdbscan.yaml`,
   `evaluation/evaluate.py`, `LICENSE`/`pyproject.toml` (MIT).
   Companion: `UMAP-RESEARCH.md` (same directory).
2. Zheng & Suo, "Reformulating Speaker Diarization as Community Detection
   With Emphasis On Topological Structure", ICASSP 2022, arXiv:2204.12112.
3. Dubey, Sangwan & Hansen, "Robust Speaker Clustering using Mixtures of
   von Mises-Fisher Distributions for Naturalistic Audio Streams",
   2018-08-18, arXiv:1808.06045 (44.48% PLTL / 53.68% AMI relative
   improvement over cosine k-means, abstract).
4. (Reserved — VBx/PLDA covered in companion report.)
5. pyannote-audio `main` (checked 2026-12-11):
   `src/pyannote/audio/pipelines/clustering.py` (`AgglomerativeClustering`
   scipy linkage + threshold + dendrogram count-forcing;
   `VBxClustering` with `constrained_assignment=True`, `constrained_argmax`
   Hungarian per-chunk assignment) and `speaker_diarization.py` (default
   `clustering="VBxClustering"`, params threshold 0.6 / Fa 0.07 / Fb 0.8).
   https://github.com/pyannote/pyannote-audio (MIT, pushed 2026-12-03)
6. Shipped clustering code checked live 2026-12-11:
   NeMo `nemo/collections/asr/parts/utils/offline_clustering.py` (NMESC,
   `nme_mat_size=512`, `n_random_trials` majority vote) and
   `longform_clustering.py` (NME parameter estimation);
   DiariZen `diarizen/clustering/VBx.py` + `diarizen/pipelines/inference.py`
   (VBx default, AHC option); 3D-Speaker `speakerlab/process/cluster.py`
   (`SpectralCluster`, `UmapHdbscan`, `AHCluster` avg-linkage cos-thr 0.4);
   WeSpeaker `wespeaker/diar/spectral_clusterer.py` (p=0.01 pruning,
   eigengap, KMeans `random_state=None`) and
   `wespeaker/diar/umap_clusterer.py` (UMAP n_neighbors=16 → PAHC
   `merge_cutoff=0.3`).
   Repos: https://github.com/NVIDIA-NeMo/Speech (Apache-2.0),
   https://github.com/BUTSpeechFIT/DiariZen (MIT, pushed 2026-08-04),
   https://github.com/modelscope/3D-Speaker (Apache-2.0, pushed 2025-12-08),
   https://github.com/wenet-e2e/wespeaker (Apache-2.0, pushed 2026-12-11),
   https://github.com/BUTSpeechFIT/VBx (licence unspecified, pushed 2024-01-15).
7. SpeechBrain `speechbrain/integrations/alignment/diarization.py`
   (develop branch, checked 2026-12-11): `spectral_embedding_sb` (sigma
   local scaling), `_deterministic_vector_sign_flip`, sparse `eigsh`,
   `do_AHC`. Header cites von Luxburg 2007 and auto-tuning spectral work.
   https://github.com/speechbrain/speechbrain (Apache-2.0, pushed 2026-11-25)
8. Raghav & Sahidullah, "Assessing the Robustness of Spectral Clustering
   for Deep Speaker Diarization", 2024-03-21, arXiv:2403.14286 (optimal
   spectral parameters and count estimation shift under domain mismatch,
   AMI/DIHARD).
9. leidenalg source: `src/leidenalg/functions.py` (`seed` kwarg documented);
   https://github.com/vtraag/leidenalg (checked 2026-12-11).
10. networkx `main`: `networkx/algorithms/community/louvain.py`
    (`louvain_communities(G, weight, resolution=1, ..., seed=None)`,
    checked 2026-12-11). scikit-learn `BayesianGaussianMixture` docstring
    (component inference), scikit-learn BSD-3 (carried from companion).
11. PyPI metadata read 2026-12-11: `leidenalg` 0.12.0 GPL-3.0-or-later,
    macosx_11_0_arm64 abi3 wheel; `igraph` 1.0.0 GPL, arm64 wheel;
    `networkx` 3.7 BSD-3-Clause py3-none-any; `python-louvain` 0.16 BSD
    sdist-only (2022); `scikit-network` 0.33.5 BSD (LICENSE file verified),
    macosx arm64 wheels; `networkit` 11.3 MIT, macosx_26_0_arm64 wheels;
    `graspologic` 3.4.4 MIT (no Louvain/Leiden in its cluster module —
    source `graspologic/cluster/__init__.py`); `von-mises-fisher` 0.0.1
    UNKNOWN licence. scikit-network source: `sknetwork/clustering/leiden.py`
    (`class Leiden(Louvain)`, `resolution`, `modularity` Dugue/Newman/Potts,
    `random_state`) and `louvain.py` docstrings (checked 2026-12-11).
12. Traag, Waltman & van Eck, "From Louvain to Leiden: guaranteeing
    well-connected communities", Scientific Reports 2019-03-26,
    DOI 10.1038/s41598-019-41695-z (verified via Crossref 2026-12-11).
    Blondel et al. 2008 Louvain (cited in scikit-network source [11]).
13. SC-pNA: Raghav et al., "Self-Tuning Spectral Clustering for Speaker
    Diarization", ICASSP 2025, arXiv:2410.00023; code
    https://github.com/nikhilraghav29/SC-pNA (MIT, pushed 2025-09-22,
    SpeechBrain-based).
14. Park et al., "Auto-Tuning Spectral Clustering for Speaker Diarization
    Using Normalized Maximum Eigengap", IEEE SPL 2020,
    arXiv:2003.02405 (+17% relative speaker-error improvement on CALLHOME,
    abstract).
15. See [13] (SC-pNA method: per-row two-cluster split, top-p% retention,
    eigengap count; DIHARD-III superiority and efficiency claims in abstract).
16. speakrs: https://github.com/avencera/speakrs (Apache-2.0, Rust, pushed
    2026-11-23) — `src/clustering/sphere_vbx.rs`,
    `scripts/generate_sphere_vbx_pf_fixtures.py` ("deterministic
    SphereVBx-PF numerical fixtures from paper equations 5-8"), checked via
    GitHub code search 2026-12-11.
17. Pálka et al., "SphereVBx: Spherical Variational Bayes Clustering for
    Simplified EEND-VC Diarization", Interspeech 2026, arXiv:2606.24528
    (2026-06-23). Table averages verified from arXiv HTML 2026-12-11:
    baseline 12.65 → SphereVBx 12.52 → MS-SphereVBx-PF 12.48 (8 benchmarks).
18. Li et al., "Speaker Diarization with Overlapping Community Detection
    Using Graph Attention Networks and Label Propagation Algorithm",
    2025-06-03, arXiv:2506.02610 (15.94% DER DIHARD-III no oracle VAD,
    abstract).
19. Wang et al., "Community Detection Graph Convolutional Network for
    Overlap-Aware Speaker Diarization", ICASSP 2023, arXiv:2306.14530.
20. Singh et al., SHARC (ICASSP 2023, arXiv:2302.12716) and E-SHARC
    (arXiv:2401.12850) — supervised hierarchical graph clustering.
21. Zelnik-Manor & Perona, self-tuning spectral clustering (local scaling),
    NeurIPS 2004. General spectral background: von Luxburg, "A Tutorial on
    Spectral Clustering", Stat. Comput. 2007 (cited by SpeechBrain [7]).
22. Dhillon & Modha, "Concept Decompositions for Large Sparse Text Data
    Using Clustering", ICML 2001 (spherical k-means).
23. Banerjee et al., "Clustering on the Unit Hypersphere using von
    Mises-Fisher Distributions", JMLR 2005.
24. Beyer, Goldstein, Ramakrishnan & Shaft, "When Is 'Nearest Neighbor'
    Meaningful?", ICDT 1999, DOI 10.1007/3-540-49257-7_15 (verified via
    Crossref 2026-12-11) — distance concentration in high dimensions.
    NN-descent: Dong, Chen & Lin, KDD 2011 (general reference).
25. arXiv API searches run 2026-12-11 for this report: "community detection"
    + speaker diarization (3 hits: [2][18][19]); Leiden + diarization (only
    [2]); "correlation clustering" + speaker (0 hits); "spherical k-means" +
    speaker (0 hits); "von Mises" + diarization ([3][17]). GitHub repo/code
    searches for SphereVBx, NeMo/SpeechBrain/WeSpeaker clustering usage,
    and vMF Python implementations as cited inline.
