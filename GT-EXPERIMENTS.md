# Ground-truth experiments (synthetic LibriSpeech pack)

Run 2026-12-11 on Admin MacBook Air M1, patched Senko clone
(`bench/load-times`, `.venv-bench`). Experiments only — no Senko code
changed, nothing committed. Scripts and data live under `.bench-probes/`
(not committed): `build_synth_pack.py`, `run_gt_experiments.py`,
`leiden_experiment.py`, `shortcase_cluster_ab.py`; results JSON in
`.bench-probes/results/`.

## Pack

Built from LibriSpeech **test-clean** (OpenSLR SLR12, CC BY 4.0, 40
speakers, 16 kHz). Recipe per `DATASETS-RESEARCH.md` §5: seeded
turn-taking (no immediate repeats, 10% repeats allowed), mixed gaps
(0.1–0.5 s / 0.5–1.5 s / rare 2.9 s), per-utterance RMS normalisation to
−26 dBFS, sample-accurate RTTM written from the mix schedule. Disjoint
speaker sets per case (longest-audio speakers first). 158 MB total in
`.bench-probes/data/pack/` with `manifest.json` (seeds, speaker map,
measured overlap %).

| Case | Duration | Speakers (GT) | Overlap | Senko path |
| --- | --- | --- | --- | --- |
| short2_3min | 183 s | 2 | 0% | spectral |
| short4_8min | 488 s | 4 | 0% | spectral |
| overlap4_10min | 601 s | 4 | 31.8% of speech | spectral |
| long4_25min | 1504 s | 4 | 0% | UMAP |
| pair19min | 1132 s | 4 | 0% | spectral (<1200 s) |
| pair21min | 1265 s | 4 | 0% | UMAP (>=1200 s) |

pair19/pair21 are the **same schedule**: pair21 is the full build,
pair19 is the prefix of turns ending ≤1140 s. Same speakers, same order,
same gaps — only length (and therefore Senko's clustering branch) differs.

Known limits (from the recipe): clean read speech, no noise/reverb/
backchannels; each LibriSpeech speaker comes from one recording channel
(channel/speaker confounded); synthetic DERs flatter Senko vs real data.
Use for switch tests, regression tests, and clustering A/B — not as a
headline accuracy claim.

## DER results (patched Senko, merged segments)

DER computed frame-based (10 ms), collar 0.25 s around GT boundaries,
optimal speaker mapping (Hungarian). Scorer self-test: identical input
→ 0.0%. Overlap-case GT frames with two active speakers take the first
active GT label (simplification; that case's DER is approximate).

| Case | DER | Miss | False alarm | Confusion | Speakers GT → hyp (merged) | Diarize time |
| --- | --- | --- | --- | --- | --- | --- |
| short2_3min | 2.84% | 2.73 | 0.11 | 0.00 | 2 → 2 | 0.82 s (incl. lazy load) |
| short4_8min | 11.10% | 2.77 | 0.62 | 7.71 | 4 → **5** | 0.77 s |
| overlap4_10min | 19.85% | 0.24 | 0.00 | 19.61 | 4 → 4 | 1.14 s |
| long4_25min | 2.69% | 2.65 | 0.04 | 0.00 | 4 → 4 | 5.83 s |
| pair19min | 2.98% | 2.89 | 0.09 | 0.00 | 4 → 4 | 1.93 s |
| pair21min | 2.99% | 2.88 | 0.10 | 0.00 | 4 → 4 | 3.76 s |

Reading:

- **Miss floor ~2.7–2.9% in every clean case.** GT segments are exact
  utterance extents including quiet heads/tails; VAD trims those. This
  is a front-end/boundary effect, identical across clustering paths —
  not a clustering difference. (Real-world DERs will differ; collar
  0.25 s already forgives ±250 ms at boundaries.)
- **Switch pair is a tie:** pair19 (spectral) 2.98% vs pair21 (UMAP)
  2.99%, same speaker counts, zero confusion both sides. Crossing
  Senko's 1200 s switch on matched material does not degrade results.
- **short4 is the one spectral failure:** 5 speakers found instead of
  4, confusion 7.71%. The A/B below shows this is a pure over-split
  (purity 1.0): spectral eigengap/KMeans chose one speaker too many.
- **Overlap case** errors are almost all confusion (19.61%): during
  overlapped windows the single embedding is a blend of two voices, so
  no clustering choice can assign it to both. Front-end limit, not a
  clusterer limit (all three clusterers score the same there).

## Clustering-stage A/B (same captured embeddings)

Embeddings+subsegments captured from Senko's own pipeline per case;
each clusterer judged against per-subsegment GT labels (majority GT
speaker per subsegment, speech subsegments only): NMI / ARI / purity,
cluster count, wall time. "Post" = Senko's existing minor-cluster
filter + `merge_by_cos=0.875` applied afterwards. Leiden via
scikit-network 0.33 (BSD), cosine kNN graph k=30, clipped-cosine
weights, symmetric union, seeded (`random_state=0`). Installed only
into `.bench-probes` venv (`.venv-bench`) for this experiment.

Long cases (N=1331–1834):

| Case | Method | Time | Clusters | NMI | ARI |
| --- | --- | --- | --- | --- | --- |
| long4_25min | UMAP+HDBSCAN (×3) | 2.73–2.76 s | 4 | 1.000 | 1.000 |
| long4_25min | Leiden res 0.3–0.6 | 0.03 s | 4 | 1.000 | 1.000 |
| pair21min | UMAP+HDBSCAN (×3) | 2.04–2.15 s | 4 | 0.997 | 0.999 |
| pair21min | Leiden res 0.3–1.0 | 0.02–0.03 s | 4 | 0.997 | 0.999 |
| pair19min | UMAP+HDBSCAN (×3) | 1.68–1.80 s | 4 | 1.000 | 1.000 |
| pair19min | Leiden res 0.3–1.0 | 0.02 s | 4 | 1.000 | 1.000 |

Short cases (N=221–922), spectral added:

| Case | Method | Time | Clusters | NMI | ARI | Purity |
| --- | --- | --- | --- | --- | --- | --- |
| short4_8min | spectral (stock) | 0.047 s | **5** | 0.945 | 0.940 | 1.000 |
| short4_8min | UMAP+HDBSCAN | 0.59 s | 4 | 0.992 | 0.995 | 0.998 |
| short4_8min | Leiden res 0.3–1.0 | 0.009 s | 4 | 0.992 | 0.995 | 0.998 |
| overlap4_10min | spectral / UMAP / Leiden | 0.01–1.03 s | 4 | ~0.60 | ~0.65 | ~0.86 |

Reading:

- On clean synthetic embeddings the clusters are essentially perfectly
  separable, so **quality ties** — but Leiden is **~100× faster** at the
  clustering step (0.02–0.03 s vs 1.7–2.8 s), seeded/deterministic, and
  needs no umap/numba/hdbscan.
- Leiden resolution: ≤1.0 is exact raw on these cases; higher
  resolutions over-split, and Senko's existing `merge_by_cos` step
  repaired every over-split case back to perfect. That makes
  "bias resolution low + merge" a safe starting rule — but it must be
  re-validated on real data (AMI anchor), where clusters are not pure.
- The short4 spectral over-split is fixed by both UMAP and Leiden on
  identical embeddings. If Senko ever replaces its short path, Leiden
  is a candidate there too — again, needs real-data validation first.

## Caveats

- Synthetic clean read speech saturates clustering quality (NMI 1.0).
  These experiments prove plumbing, the switch, speed, and determinism
  properties — **not** real-world accuracy. Next step per
  `DATASETS-RESEARCH.md` §6: stream 4 AMI-IHM test meetings as the
  real-data anchor and rerun this same A/B there.
- DER scorer is a local implementation (collar 0.25 s, first-active-GT
  on overlap frames). Cross-check with pyannote.metrics before quoting
  DERs outside this repo.
- Leiden results depend on resolution choice; the sweep above used
  ground truth to read the table. A no-ground-truth selection rule
  (stability plateau, per `HIGH-DIM-CLUSTERING-RESEARCH.md` §5) still
  needs its own test on AMI.

## Reproduce

```
.venv-bench/bin/python .bench-probes/build_synth_pack.py      # needs test-clean in .bench-probes/data/
.venv-bench/bin/python .bench-probes/run_gt_experiments.py    # DER table + embeddings capture
.venv-bench/bin/python .bench-probes/leiden_experiment.py     # long-case A/B (needs scikit-network)
.venv-bench/bin/python .bench-probes/shortcase_cluster_ab.py  # short-case A/B
```

Raw results: `.bench-probes/results/gt_experiments.json`,
`leiden_experiment.json`, `shortcase_cluster_ab.json`.
