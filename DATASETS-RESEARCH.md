# Speaker diarization ground-truth datasets for Senko — research report

_Research date: 2026-12-11. Research only: no dataset was downloaded, no code was
changed. Sizes/licences below were checked on primary pages (official corpus
pages, LDC catalogue, OpenSLR, arXiv papers, Hugging Face API) on that date.
Where a page could not be checked, this report says so plainly._

## Plain-language summary

- Senko already scores itself on 8 public sets (see §1). Those sets are good,
  but they mix file lengths in uncontrolled ways. Almost none of them isolate
  the one thing Senko's code switches on: file length at 20 minutes.
- The best truly new ready-made sets to add are **DIHARD III** (hard, short
  clips, many domains — but LDC-paywalled) and **MagicData-RAMC** (Mandarin,
  ~31-minute two-speaker conversations — but one 15 GB download and a
  No-Derivatives licence). **LibriCSS** is the best controlled test of
  overlapping speech, because its overlap amount is set by design (0–40%).
- Real long-form ground truth is **not** scarce: AMI, ICSI, AISHELL-4,
  AliMeeting, RAMC, EasyCom and Earnings-21 all have files over 20 minutes.
  What is scarce is a *small, free, instantly downloadable* pack that also
  gives a clean 19-minute vs 21-minute pair. For that, the best recipe is to
  build synthetic conversations from LibriSpeech test-clean (346 MB,
  CC BY 4.0) with known timings — see §5.
- **Download first: LibriSpeech test-clean** (to build the controlled
  short/long pack the same day), and stream a small AMI-IHM test subset
  straight after it as the real-data anchor. §6 sizes this for an M1 with
  8 GB RAM.

How to read this report: DER = diarization error rate (lower is better; it
counts missed speech + false-alarm speech + wrong-speaker speech, divided by
total reference speech). RTTM is the standard text format for "who spoke
when" labels. A "collar" is a small time window around each turn boundary
that scoring ignores, to forgive tiny timing differences.

## 1. What Senko already evaluates on — and the length audit

Source: `evaluation/evaluate.py` and `evaluation/README.md` in this repo
(checked 2026-12-11). Senko runs via OpenBench on Hugging Face (HF) mirrors,
test split only, with OpenBench defaults `collar=0.0`, `skip_overlap=False`
(scores overlapping speech; the system can only output one speaker at a time,
so overlap counts against it — see §4).

Senko's clustering switch, from `senko/diarizer.py` (`_perform_clustering`,
checked 2026-12-11): last subsegment end `< 1200 s` (**< 20 min → spectral
clustering**), otherwise **UMAP+HDBSCAN**. Input must be 16 kHz mono 16-bit
WAV (`_validate_wav_file`). CAM++ embeddings were trained on English +
Mandarin (Senko README FAQ), so English and Mandarin sets matter most.

| Set (Senko / OpenBench name) | HF mirror | Ready timestamps? | Files / hours (test) | Speakers per file | Exercises 20-min switch? | Language | Licence on HF card / upstream | Download burden |
|---|---|---|---|---|---|---|---|---|
| AISHELL-4 | `argmaxinc/aishell-4` | Yes — start/end/speaker lists in HF parquet | 20 sessions; paper eval = 12.72 h, avg ≈38 min/session | 4–8 | **Long path** (mostly ≥20 min) | Mandarin | HF card: none stated. Upstream OpenSLR SLR111: **CC BY-SA 4.0** | HF test download ≈5.24 GB (whole test mirror). Upstream `test.tar.gz` 5.2 GB; train parts 7/25/14 GB — do not pull train |
| AliMeeting | `argmaxinc/ali-meetings` | Yes | 20 sessions, 10 h test; each session 15–30 min | 2–4 | **Straddles the switch** — the only current set that does | Mandarin | HF: CC BY-SA 4.0. Upstream OpenSLR SLR119: **CC BY-SA 4.0** | HF test ≈9.77 GB. Upstream `Test_Ali.tar.gz` 8.90 GB (far + near audio) |
| AMI-IHM / AMI-SDM | `diarizers-community/ami` (`ihm`, `sdm`) | Yes | 16 test meetings per subset; corpus = 100 h | Small meeting teams (verify count per file when packing) | **Long path** | English (mostly non-native speakers) | HF: CC BY 4.0. Upstream AMI page: released under **CC BY 4.0** (checked 2026-12-11) | HF whole dataset ≈10.3 GB per subset, but test split alone ≈1.04 GB decoded per subset — stream/select test only |
| ICSI | `argmaxinc/icsi-meetings` | Yes | 75 examples in HF test mirror; ≈8.17 GB download — this mirror's "test" is effectively the whole ~72 h corpus | Varies by meeting (verify when packing) | **Long path** | English | HF: CC BY 4.0. Upstream ICSI page could not be loaded on 2026-12-11 (timeout/403) — **licence unverified from upstream**; treat HF label with care (§7) | ≈8.2 GB if pulled whole — stream a subset instead |
| VoxConverse | `diarizers-community/voxconverse` | Yes | 232 test clips (HF dataset_info). Dev+test = "over 50 hours" (Oxford page) | From 2 to many (debates/news chosen for lots of overlap) | **Short path** (YouTube clips, minutes long) | English (HF card) | HF: CC BY 4.0. Upstream Oxford page: CC BY 4.0 for the dataset, but **copyright in the videos stays with the original owners** | HF dev+test ≈7.30 GB; one test shard ≈0.45 GB — stream/select |
| AVA-AVD | `argmaxinc/ava-avd` | Yes | 54 test clips (HF dataset_info) | Often many; frequent off-screen speakers | **Short path** | English-language films/TV (soundtrack) | HF card: **no licence field — unclear**. Do not redistribute audio from this mirror without checking AVA terms (§7) | HF test ≈0.51 GB — cheap, but hard (Senko DER ≈0.72 in repo tables) |
| Earnings-21 | `argmaxinc/earnings21` | Yes (+ transcript, word speakers) | 44 calls, 39 h 15 min total (paper), avg ≈54 min/call | Presentation + Q&A panels (many per call; count in metadata) | **Long path only** | English | HF: CC BY-SA 4.0 (verify against source-audio rights before redistributing, §7) | HF test ≈8.72 GB — stream/select |

**Audit conclusions**

1. Long path is covered (AISHELL-4, AMI, ICSI, Earnings-21, part of
   AliMeeting). Short path is covered only by VoxConverse and AVA-AVD —
   both are "in-the-wild video", with music, effects and off-screen speech.
   There is **no clean, ordinary short-clip set** (plain conversation,
   <20 min) in the current eval. DIHARD III and CALLHOME would fill that.
2. Nothing isolates the 20-minute switch. AliMeeting straddles it
   (15–30 min sessions) but uncontrolled: files just under and over 20 min
   differ in speakers, room and content too. A controlled 19 vs 21 min pair
   has to be built (§5) or sliced deliberately (e.g. LibriCSS mini-sessions
   are 10 min = short; full LibriCSS sessions ≈60 min = long).
3. Mandarin long-form is covered (AISHELL-4, AliMeeting), but both are
   multi-channel array recordings. RAMC (below) adds Mandarin *dialogue*
   recorded on phones — a different, realistic condition.
4. Senko's repo DERs are much worse on AVA-AVD (≈0.72) than every other set.
   That is expected for audio-only scoring of film audio, but note Senko's
   output post-processing (drop segments ≤0.78 s, merge gaps ≤4 s — see
   `senko/diarizer.py`, `_merge_segments`) will also hurt on short-turn data
   like AVA-AVD and MSDWild. Score `raw_segments` as well as
   `merged_segments` on such sets (§4, §7).

## 2. Candidate table — sets NOT already in Senko's eval

All entries checked 2026-12-11 unless stated. "Timestamps?" means ready-made
speaker segments with times (RTTM or equivalent), not just speaker labels.

| Name | Link (primary) | Timestamps? | Hours / files | Speakers per file | Long-form ≥20 min? | Language | Licence | Download size / access friction | Condition notes |
|---|---|---|---|---|---|---|---|---|---|
| **DIHARD III** (Dev + Eval) | LDC catalogue LDC2022S12 (Dev), LDC2022S14 (Eval); paper arXiv:2012.01477 | **Yes** — RTTM per recording + UEM scoring regions (LDC page) | Dev Core 181 rec / 23.94 h, Full 254 / 34.15 h. Eval Core 184 / 22.73 h, Full 259 / 33.01 h (paper Table 1) | 1 to 6+ depending on domain | **No** — all files are 5–10 min selections. Short/spectral path only | English + Mandarin Chinese (LDC page) | **LDC User Agreement, fees apply** (membership/purchase). Not free, not redistributable | LDC web download after licence/fee. No HF mirror found in HF search on 2026-12-11. `"dihardchallenge.org"` did not resolve from this machine that day; use LDC catalogue links | 11 domains: audiobooks, meetings, clinical interviews, restaurants, web video, telephone speech (new narrowband domain from unreleased Fisher Phase II), etc. Overlap ≈9–11%, speech ≈78–80%. Official scoring: dscore 1.0.1, **no collar, overlap scored** (DER + JER). High adoption: challenge leaderboards; pyannote lists DIHARD 3 DER ≈20.2% (community-1; collar settings not stated there — do not compare directly to Senko's collar-0 numbers) |
| **LibriCSS** | Paper arXiv:2001.11482; code/data script github.com/chenzhuo1011/libri_css (`dataprep.sh` pulls a Google Drive zip) | **Yes** — ground-truth utterance timings from the playback schedule (the audio is LibriSpeech utterances replayed from loudspeakers; timings are known exactly) | 10 h: 10 sessions ≈1 h each; each session = six 10-min mini-sessions | 8 per mini-session (drawn from 40 LibriSpeech test-clean speakers) | **Both, by slicing**: mini-session = 10 min (short path); whole session ≈60 min (long path) | English | Code repo: MIT. Underlying LibriSpeech: **CC BY 4.0**. Terms inside the data zip itself were not verified — check before redistributing derived audio | Google Drive zip via the repo script; exact zip size not stated on the pages checked. Friction is Drive sharing, not a form/fee | 7-channel circular array in a meeting room (a mono mic-0 version is generatable by the repo's dataprep). Overlap ratio **set by design: 0 / 10 / 20 / 30 / 40%**, plus short-gap (0.1–0.5 s) and long-gap (≈2.9–3.0 s) variants. Best controlled overlap ladder available. Made for speech separation; diarization ground truth is a by-product but is exact |
| **MagicData-RAMC** | OpenSLR SLR123; paper arXiv:2203.16844 | **Yes** — manual speaker voice-activity timestamps (segments with start/end in ms) | 180 h; 351 conversations, avg 30.80 min (min 14.06, max 33.02). Test: 43 conversations / 20.64 h | 2 per conversation (dialogue) | **Yes, mostly** — nearly all >20 min (a few down to 14 min give short-path cases too) | Mandarin | **CC BY-NC-ND 4.0** (non-commercial, no derivatives). Local bench use is fine; do **not** publish a converted/repacked version of the audio | OpenSLR: one `MagicData-RAMC.tar.gz` **[15 GB]**, all splits together. No small test-only download offered there — all-or-nothing is the main cost | 16 kHz, recorded on mobile phones in quiet rooms, spontaneous dialogue, 663 speakers, 15 topic domains. Very relevant to CAM++ (Mandarin) and currently unused by Senko. Adoption: pyannote benchmark lists RAMC DER ≈20.8% (community-1) |
| **CALLHOME diarization** (= CALLHOME part of NIST SRE 2000) | LDC2001S97 (2000 NIST SRE); split lists github.com/BUTSpeechFIT/CALLHOME_sublists; Kaldi recipe `egs/callhome_diarization/v2` | **Yes** — reference segmentations for the CALLHOME portion are the standard basis for the Kaldi/BUT splits (`callhome1`, `callhome2`) | Whole SRE 2000 release: 148.9 h, 10,328 files (LDC page). The CALLHOME diarization subset is smaller — count it from the BUT list files when packing | 2 | No — telephone calls, minutes long | English (the Ahumada Spanish part is separate/optional) | **LDC User Agreement, fees apply** | LDC download after licence/fee. Unofficial HF mirrors exist (search on 2026-12-11 found several); licence risk — prefer LDC source | 8 kHz, 8-bit mu-law, single channel. Classic two-speaker telephone diarization benchmark (used by UIS-RNN, Kaldi x-vector recipe, pyannote CALLHOME ≈26.7%). Channel mismatch is real: narrowband telephone audio upsampled to 16 kHz gives CAM++ no extra information — expect worse DER, but it is *comparable* to published numbers |
| **Fisher English** (+ Switchboard-1) | LDC2004S13 (Part 1) + LDC2005S13 (Part 2, speech); transcripts LDC2004T19/LDC2005T19. Switchboard-1: LDC97S62 | Word/turn timings exist in transcripts; a diarization RTTM must be derived | Fisher total: 11,699 conversations, ≈1,960 h, each call **up to 10 min**. Switchboard-1: ≈260 h, ~2,400 conversations, 543 speakers | 2 | No (≤10 min calls) | English | **LDC User Agreement, fees apply** | LDC download; very large if whole — subset by call | 8 kHz mu-law, **2 channels = one channel per caller**. Pitfall: if you keep channels separate, diarization is trivially "which channel" — you must mix to mono as a real recording would sound. Useful as telephone stress test and as synthetic feedstock (word timings known), poor as a headline Senko set because of the 8 kHz/channel mismatch. DIHARD III's telephone domain comes from Fisher Phase II (unreleased), so Fisher ≠ DIHARD III telephone data |
| **MSDWild** | github.com/X-LANCE/MSDWILD; HF `taocode/MSDWild` (CC BY 4.0 label on HF — see licence note) | **Yes** — RTTM files on GitHub (`rttms/all.rttm` etc.) | ≈80 h of segment time across 3,143 clips (counted from the public RTTM on 2026-12-11: median clip 40 s, p95 299 s, only 16 clips ≥20 min) | Median 2, p95 5, max 10 (from RTTM, 2026-12-11) | **Almost never** — short clips only in practice | Mostly Chinese TV/online programmes + English material (audio-visual "in the wild" origin; HF/GitHub do not give a clean language split — **unverified**) | **Research-only agreement** (`MSDWILD_license_agreement.pdf` in repo); README warns videos may be removed at an owner's request. HF CC BY label does **not** override this — do not redistribute | Audio wavs: Google Drive zip **7.56 GB** (video parts 43 GB+ — not needed for audio-only Senko). HF mirror exists but check rights first | Real programme audio: music, effects, accents, fast turns. Good hard short-clip set; useless for the long path unless you concatenate clips (but speaker IDs are per-clip face tracks, so concatenation across clips is not valid ground truth) |
| **EasyCom** | github.com/facebookresearch/EasyComDataset; paper arXiv:2107.04174 | **Yes, after conversion** — JSON voice-activity + transcription + participant IDs (frames, not RTTM) | 5 h 18 min high-quality data within 6.6 h total; ≈30-min sessions | Varies by session (small groups around a table) | **Yes** — sessions ≈30 min are long-path files | English | **CC BY-NC 4.0** (repo LICENSE) | GitHub Releases: 33 parts × ≈2.15 GB = **≈71 GB total** (video + 6-channel audio + poses). All-or-nothing tar. Poor fit for an 8 GB-RAM laptop as a first download | Noisy restaurant conversations (cocktail-party). Glasses 6-channel array audio is the realistic Senko input; per-participant headset mics are oracle-clean channels (using them would cheat). Conversion work: JSON frame timings → RTTM, pick/downmix array channel |
| **Ego4D diarization (AVD challenge)** | Paper arXiv:2110.07058; Ego4D site (Meta) | Yes for the challenge subset (who-spoke-when / active-speaker labels) — exact label format for audio-only use not verified here | Whole Ego4D corpus is 3,670 h of egocentric video; the diarization-labelled subset is far smaller (count not verified on 2026-12-11) | Varies; wearer + nearby people | Mixed; clips are short | Multilingual (74 locations) | Ego4D licence agreement (registration/download via Ego4D) — friction + terms to check | Huge video downloads; audio extraction burden. pyannote lists Ego4D (dev) DER ≈46.8% | Egocentric, moving camera/mic, background chatter. Interesting hard set, wrong shape for a first bench pack |
| **Podcasts / long-form broadcast** | "This American Life" benchmark, Mao et al. 2020 (arXiv:2005.08072) | Episode transcripts with speaker/segment labels were used by the authors; a clean public RTTM release was **not verified** on 2026-12-11 | Hour-long episodes | Varies (host, guests, taped segments) | **Yes** — ~1 h files, ideal long-path shape | English | Unclear — **no public download route verified**; treat as "labels exist in the paper's setup, obtainability unconfirmed" | Unknown | Searched 2026-12-11: **no public Spotify podcast diarization set with ready RTTM was found**. Earnings-21 (already in Senko's eval) is the practical podcast-shaped stand-in: 44 calls, ≈54 min avg, multi-speaker Q&A |
| CHiME-6 dinner parties (related) | CHiME challenge data (not checked in depth on 2026-12-11) | Yes (challenge references) | 20 dinner-party sessions, 4 friends each | 4 | Yes (long sessions) | English | Challenge licence — unchecked here | Multi-microphone; mono choice matters | Mentioned only because DIHARD III's restaurant domain and CHiME-6 overlap in spirit. Multi-mic dinner audio is very hard (best DIHARD-II-era CHiME-6 DERs were >45% even with oracle speech segmentation, per DIHARD III paper). Not a starter set |

Sets considered and set aside: **REPERE** (French broadcast; pyannote
benchmarks it, but CAM++ is English/Mandarin — low value here) and
**Webinar/lecture corpora without public RTTM** (none verified).

## 3. Speaker-labelled corpora WITHOUT timestamps — feedstock for synthetic ground truth

These have speaker labels per utterance/file but no "who spoke when" timing
inside a multi-speaker file. They become ground truth only after you build
files yourself (§5). Judged honestly:

| Corpus | Link | What labels exist | Size | Language | Licence / access | Conversion burden & honesty notes |
|---|---|---|---|---|---|---|
| **LibriSpeech** (test-clean / dev-clean best) | OpenSLR SLR12 | Speaker ID per utterance (`utt2spk`); utterance boundaries are exact (16 kHz read speech, carefully segmented) | ~1,000 h total. **test-clean.tar.gz 346 MB, dev-clean 337 MB** (OpenSLR page, 2026-12-11). test-clean = 40 speakers (the pool LibriCSS drew its 8-speaker mini-sessions from) | English, read audiobooks | **CC BY 4.0** (OpenSLR). No form, no fee. Synthetic audio built from it can be shared with attribution | Low burden: already 16 kHz mono. Limits: read speech (no disfluency/backchannels), clean/quiet, one recorder per book — DER will look optimistic vs real conversation. Perfect for controlled length/overlap/speaker-count tests |
| **VoxCeleb1 / VoxCeleb2** | Oxford VGG voxceleb page | Speaker identity per clip (clip = mostly one speaker, ≥3 s). **No timestamps** for other voices in the clip | VC1: >150k utterances, 1,251 speakers. VC2: >1M utterances, 6,112 speakers. Combined >2,000 h | Mostly English (international celebrities/accents) | Oxford download route involves a form/password step (VoxConverse page describes the same pattern); privacy notice applies. **Derived-audio redistribution rights unclear — do not publish synthetic packs built from VoxCeleb without checking terms** | Medium burden: utterance edges may contain interviewer speech, music, laughter. Trim heads/tails (≥0.3–0.5 s) or crop the middle. Realism is high (noisy, YouTube-sourced) — the best *realism* feedstock, the worst *licence* feedstock |
| **CN-Celeb (1 & 2)** | Paper arXiv:1911.01799 (v1) / arXiv:2012.12468 (multi-genre) | Speaker identity per utterance, 11 genres | >130,000 utterances, 1,000 Chinese celebrities (v1 abstract) | Mandarin Chinese (genres include interview, singing, speech, etc.) | **Access route not verified** on 2026-12-11 (no official download page reached; HF mirrors are unofficial). Licence unclear — flag before any use beyond reading the paper | Same edge-trimming burden as VoxCeleb. This is the natural Mandarin feedstock *if* access/licence can be established; until then prefer RAMC segments (already timestamped) or AISHELL-1-style read Mandarin (verify its OpenSLR page before use — not checked here) |
| **AISHELL-1** (Mandarin read) | OpenSLR (page not fetched in this pass — verify before use) | Speaker ID per utterance | — (not verified here) | Mandarin, read | — (not verified here) | Listed only as the obvious Mandarin-read option to verify; do not assume size/licence from memory |
| **MUSAN + RIRs** (augmentation, not ground truth) | OpenSLR SLR28 | Noise/music/speech clips + room impulse responses, 16 kHz | `rirs_noises.zip` 1.3 GB (OpenSLR page) | — | Apache 2.0 (OpenSLR page) | For making synthetic packs less clean: room reverb + background noise at chosen SNR. Optional for v1 of the recipe |

Warning that applies to all of the above: a 2025 study ("Can We Really
Repurpose Multi-Speaker ASR Corpus for Speaker Diarization?", ASRU 2025,
arXiv:2507.09226) shows that segment boundaries taken from ASR corpora are
often loose vs diarization annotation standards, which inflates/distorts
DER and teaches models dataset-specific looseness. Synthetic concatenation
avoids that specific problem (your boundaries are exact by construction),
but only if you trim utterance edges honestly and do not label silence,
music or another speaker's voice at clip edges as your target speaker.

## 4. Scoring: DER/JER from RTTM — settings that change the answer

- **DER** = (missed speech + false-alarm speech + wrong-speaker time) /
  total reference speech time. Report the three parts separately when
  diagnosing Senko (VAD misses vs clustering confusion look identical in a
  single DER number).
- **Tooling.**
  - `pyannote.metrics` (docs checked 2026-12-11): `DiarizationErrorRate`
    with `collar` (default **0.0**) and `skip_overlap` (default **False**),
    plus UEM (scoring-region) support. Collar semantics: `collar=X` removes
    X/2 seconds on each side of every reference boundary (so the common
    "0.5 s collar" forgives ±250 ms). Reads RTTM via pyannote.database.
  - **NIST SCTK `md-eval`** (legacy canonical): still the reference in many
    recipes (AMI setup links both dscore and md-eval scoring paths).
  - **dscore** (used by DIHARD III, v1.0.1): official DIHARD III scoring
    used **no forgiveness collar and scored overlapped speech**, reporting
    DER **and JER** (Jaccard error rate — punishes missed/extra speakers
    harder; a disappeared minor speaker barely moves DER but moves JER).
  - **OpenBench** (Senko's current harness): DER + speaker-count accuracy,
    defaults collar 0.0 / skip_overlap False — i.e. already DIHARD-style
    strict. Keep that as the headline setting for continuity.
- **Overlap floor for Senko:** Senko's README states output has no
  overlapping segments (one speaker max at any time). Therefore every
  overlapped region contributes at least ~half its second-speaker time as
  missed speech. With overlap at ~10% (AMI/DIHARD-like) that is a DER floor
  of roughly 5 points before any clustering error; LibriCSS at 40% overlap
  raises the floor dramatically. Always report `skip_overlap=True` alongside
  the main number on high-overlap sets, or readers will misread a design
  limit as a clustering failure.
- **UEM regions:** DIHARD/AMI references score only specified regions.
  Scoring the whole file instead inflates false alarms in intros/outros.
  If a pack strips UEMs, say so.
- **Post-processing interaction:** score both `merged_segments` (what users
  get) and `raw_segments` (pre-merge) on short-turn sets. Senko merges gaps
  ≤4 s and drops segments ≤0.78 s (`_merge_segments`), which is sensible for
  podcasts and costly for film/TV rapid turns.
- **Never compare DERs across collar settings.** Several published tables
  (including pyannote's own benchmark table, checked 2026-12-11) do not
  state collar on the page. Quote them as "published DER (settings
  unstated)" unless you re-score.

## 5. Ranked shortlist + synthetic recipe

### Best ready-made for SHORT clips (<20 min, spectral path)

1. **DIHARD III Dev Core** (181 files × 5–10 min, 23.94 h) — best domain
   coverage and comparability (challenge + pyannote), English + Mandarin,
   exact RTTM. Blocker: LDC licence/fees. If your organisation already has
   LDC access, this is candidate #1. Dev (not Eval) so Eval stays untouched
   as a held-out check.
2. **VoxConverse test subset** (already in Senko's eval — keep, but subset
   it) — free, no form (HF mirror), in-the-wild. It is the only free short
   set you can pull today without a licence purchase.
3. **LibriCSS mini-sessions** (10 min each, 8 speakers) — best *controlled*
   short test, including the overlap ladder. Slightly artificial (replayed
   read speech), which is a feature for diagnosis and a limit for realism.
4. **MSDWild subset** — hardest realistic short clips; research-only terms
   and 7.56 GB audio zip make it a later add, not a starter.

### Best ready-made for LONG form (≥20 min, UMAP+HDBSCAN path)

1. **AMI-IHM test subset** (already in Senko's eval — subset it) — real
   meetings, published comparability (pyannote ≈17–19% DER band), free
   mirror. SDM variant already in eval too; IHM is the cleaner condition.
2. **MagicData-RAMC test slice** (43 conversations, 20.64 h, avg ≈29 min
   each) — the strongest *new* long-form set: Mandarin dialogue, phone
   recordings, manual timestamps, 2 speakers (hard in a different way: long
   turns, similar pairs). Costs: 15 GB all-or-nothing download, CC BY-NC-ND
   (local use only, no published derivatives).
3. **AliMeeting / AISHELL-4 test subsets** (already in eval) — Mandarin
   meeting arrays; AliMeeting's 15–30 min sessions straddle the switch.
   Both need a deliberate mono-channel choice (§7).
4. **EasyCom sessions** (≈30 min) — real noisy long-form, but ≈71 GB and
   JSON→RTTM conversion. Later, if noise robustness becomes the question.
5. **Earnings-21 subset** (already in eval) — podcast-shaped long files,
   many speakers; heavy HF mirror (8.7 GB) — stream a few calls only.

### Synthetic recipe (best when you need exact lengths / the 20-min pair)

Real long-form ground truth is **not** scarce (§2); what real sets cannot
give you is a controlled pair that differs *only* in length, at exact
lengths (19 vs 21 min), with exact overlap amounts. Build that from
LibriSpeech test-clean:

1. **Feedstock:** LibriSpeech `test-clean` (346 MB, CC BY 4.0, 40 speakers,
   16 kHz mono WAV/FLAC per utterance, exact utterance boundaries). Keep a
   held-out speaker list separate from any speakers used for tuning.
2. **Trim honestly:** drop the first/last ~100 ms of each utterance (or use
   the corpus segments as-is — LibriSpeech segments are already tight).
   Never pad with another speaker's audio.
3. **Turn-taking:** choose N speakers (run 2, 4 and 8). Alternate speakers
   with no immediate repeats (allow ~10% same-speaker repeats for realism).
   Gaps: mix short (0.1–0.5 s), medium (0.5–1.5 s) and a few long (2.9 s)
   silences; also generate pure 0%-overlap short-gap and long-gap files
   (LibriCSS 0S/0L conditions) as controls.
4. **Overlap:** to hit a target overlap ratio, start the next turn before
   the previous ends by a sampled 0.2–2 s. Mix sample-accurately (no
   crossfade except a 5 ms click guard). Generate the ladder 0 / 10 / 25 /
   40% at fixed length (10 min) so overlap is the only variable.
5. **Lengths:** short files 5 and 15 min; long files 25, 45 and 60 min;
   plus the threshold pair **19 min and 21 min built from the same speaker
   set and same recipe** — this pair is the direct test of Senko's
   1200-second switch.
6. **Levels:** peak/RMS-normalise each utterance into a common range before
   mixing, so "louder speaker wins" is not the hidden variable. (Senko has
   no per-speaker gain handling; uncontrolled loudness differences are a
   real-world effect worth one separate variant, not an accident in all.)
7. **Ground truth:** the build script writes RTTM directly from the mix
   schedule (sample-accurate start/duration/speaker, overlaps included),
   plus a manifest (seed, utterance IDs, speakers, gaps, overlap plan).
   Publish recipe + manifest + seed; the audio itself is CC BY-derived from
   LibriSpeech, so sharing the generated WAVs with attribution is acceptable.
8. **Difficulty variants (add one at a time):** (a) room reverb — convolve
   the *finished mix* with one RIR from OpenSLR SLR28; (b) noise — add
   MUSAN noise at 20 dB then 10 dB SNR; (c) telephone — downsample to
   8 kHz mu-law and back up (label it telephone; do not mix it into the
   headline score).
9. **Known limits (state them wherever results are shown):** read speech,
   no backchannels/disfluencies/laughter as labelled turns, quiet/clean
   base recordings, each LibriSpeech speaker comes from one book-recording
   channel (channel and speaker are confounded — a system can cheat by
   clustering channels). Synthetic DERs will flatter Senko vs real data.
   Use the recipe for regression tests, switch tests and overlap diagnosis,
   **not** as a headline accuracy claim. For a realistic-feedstock variant,
   VoxCeleb utterances can replace LibriSpeech (trim edges hard) — but then
   do not redistribute the generated audio (§3).

## 6. Starter pack for an M1 with 8 GB RAM (download this, in this order)

Keep total audio ≈4–5 h (≈0.5–0.6 GB as 16 kHz mono WAV at 115 MB/h) and
total download ≈2 GB. Stream/select from HF mirrors — do not pull whole
corpus mirrors (ICSI test mirror alone is 8.2 GB; AliMeeting test 9.8 GB).

1. **LibriSpeech test-clean — 346 MB, first.** OpenSLR SLR12, CC BY 4.0, no
   form. Build the §5 synthetic pack the same day: 10-min overlap ladder
   (0/10/25/40%), 15-min and 25-min files at 2/4/8 speakers, and the
   19-min vs 21-min threshold pair. Generated audio ≈2 h ≈230 MB on disk.
   This alone tests both Senko paths, speaker-count scaling and overlap
   handling with zero licence friction.
2. **AMI-IHM test subset via HF streaming** (`diarizers-community/ami`,
   config `ihm`, split `test`): take the first 4 meetings only (≈2–2.5 h
   audio). Real long-form anchor with published comparability. Save each as
   mono WAV + RTTM locally; discard the stream cache after. (HF test split
   decoded size is ≈1.04 GB for all 16 meetings — 4 meetings is the
   M1-sized slice.)
3. **VoxConverse test subset via HF streaming** (`diarizers-community/
   voxconverse`, split `test`): take ~20 clips totalling ≈1 h. Real short
   clips (spectral path) with overlap/music/noise. Note: the HF card's
   example-usage block shows stale split counts (16 test rows) — trust the
   dataset_info/API counts (232 test) and print your pack's own duration
   histogram.
4. **Mandarin long-form (second wave, when ready):** either (a) 2 sessions
   of AISHELL-4 test streamed from `argmaxinc/aishell-4` (≈5.2 GB mirror —
   take 2 of 20 rows, fix one mono channel and document which), or
   (b) RAMC test conversations *if* the 15 GB OpenSLR tar is acceptable on
   the bench machine's disk (43 conversations, 20.64 h — take a handful).
   RAMC is the better data; AISHELL-4 is the smaller download. Decide by
   disk space, not by preference.
5. **Skip for now:** DIHARD III / CALLHOME / Fisher (LDC fees — revisit only
   with institutional LDC access), EasyCom (≈71 GB), Ego4D (video-scale),
   MSDWild audio zip (7.56 GB, research-only — revisit for hard-short-set
   stress tests), full ICSI/AliMeeting/Earnings-21 mirrors (stream subsets
   if needed for scale-up runs).

Pack hygiene: every file in the pack gets a duration histogram printout
(counts <20 min vs ≥20 min), speaker-count-per-file table, and overlap
percentage computed from the RTTM — before any Senko run. That 1-step audit
is what turns "we ran dataset X" into evidence about which Senko path was
actually exercised. Store packs as WAV + RTTM pairs (Senko's native input),
with the source/path/licence recorded in a pack README. Keep packs local;
redistribute only the LibriSpeech-derived synthetic pack (CC BY) and
recipe/manifests.

## 7. Pitfalls

**Licence traps (read before copying anything into a repo or PR)**

- **LDC sets are paywalled, not "free academic".** DIHARD III (LDC2022S12/
  S14), CALLHOME/SRE 2000 (LDC2001S97), Fisher (LDC2004S13/LDC2005S13) and
  Switchboard (LDC97S62) sit behind the LDC User Agreement with fees.
  Unofficial HF/GitHub mirrors of these circulate; using one does not make
  the rights clear. Do not commit derived audio from LDC sources.
- **HF mirror licence labels describe the mirror repo, not always the
  underlying rights.** Examples checked 2026-12-11: VoxConverse HF says
  CC BY 4.0 while Oxford notes video copyright remains with original
  owners; MSDWild HF says CC BY 4.0 while the upstream repo imposes a
  research-only agreement and warns material may be removed on request;
  Earnings-21 HF says CC BY-SA 4.0 for audio sourced from Seeking Alpha
  earnings calls. For local benchmarking this is usually low-risk; for
  *redistributing a pack* it is not. When in doubt, share recipes and
  manifests, not audio.
- **NonCommercial / NoDerivatives:** EasyCom is CC BY-NC 4.0; RAMC is
  CC BY-NC-ND 4.0. ND means a converted (resampled/downmixed) pack is a
  derivative — fine on your own machine for evaluation, not fine to publish
  as a redistributed dataset. NC excludes commercial use of the pack.
- **Unclear = treat as no-rights.** AVA-AVD's HF card has no licence field;
  CN-Celeb's official access route was not verified in this pass; the
  ICSI upstream page did not load (2026-12-11). "Unclear" entries above are
  marked as such — resolve them before building on those sets.

**Annotation quirks**

- AMI diarization references in the common BUT/pyannote setup are derived
  from word annotations (two variants exist: words-only, or words+vocal
  sounds; the setup maintainers prefer words-only and note inconsistencies
  in vocal-sound marking). Know which variant your pack uses.
- DIHARD III boundaries: shuffled from manual DIHARD II segmentation where
  it existed, otherwise turn transcription + Kaldi forced alignment. Good,
  but not sample-perfect — another reason collar choice must be stated.
- ICSI segmentation is semi-automatic (developed by tracking dialogue flow
  with per-speaker mics). Expect looser boundaries than DIHARD's spec.
- LibriCSS timings are exact by construction (known playback schedule) —
  unusually clean ground truth. Do not generalise its DER to human-annotated
  sets.
- MSDWild speaker IDs are per-clip face-track IDs (0,1,2… restarted per
  clip in the RTTM). They are not global identities; never concatenate
  MSDWild clips and carry IDs across.
- AVA-AVD labels include off-screen speakers (by design). Audio-only DER
  will be punished for speech that is genuinely hard to attribute from
  audio alone; published audio-visual DERs are not comparable.
- Earnings-21 sample rates vary by file (11.025–44.1 kHz in the paper's
  Table 1). Resampling to Senko's 16 kHz is required; an 11 kHz source
  upsampled stays narrowband in information terms.

**Channel traps (the silent DER changer)**

- Multi-channel originals must be reduced to mono by a *documented* rule:
  AISHELL-4 (8-ch circular array), AliMeeting (8-ch far-field + headset
  near-field — far vs near is a different task), AMI (IHM headset-mix vs
  SDM single distant mic: Senko repo DER ≈0.27 vs ≈0.30–0.32), LibriCSS
  (7-ch; repo dataprep can emit mic-0 mono), EasyCom (6-ch glasses array;
  do not substitute oracle headset channels), Fisher/Switchboard (2-ch =
  one channel per caller; mixing to mono is mandatory or the task leaks).
- Channel choice can move DER by several points. A pack README that does
  not state the mono rule is not reproducible.

**Scoring traps**

- Collar and skip_overlap settings change DER by points, especially on
  short-turn data. Headline Senko numbers here use collar 0 / overlap
  scored (OpenBench + DIHARD-style). Published comparison numbers often
  omit their settings — re-score or label them "settings unstated".
- No-UEM scoring (whole file) vs UEM-restricted scoring changes false
  alarms. State which regions were scored.
- Senko's merged output drops ≤0.78 s segments and merges ≤4 s gaps: on
  rapid-turn sets this is a real DER cost, not noise. Report raw-segment
  DER alongside merged DER when diagnosing AVA-AVD/MSDWild-style data.
- File-length slicing changes the task: cutting a 60-min session into
  10-min files moves it from UMAP+HDBSCAN to spectral clustering and
  shrinks speaker-count context. Always publish the pack's duration
  histogram with results (§6).
- Speaker-count accuracy (already in OpenBench) should travel with DER:
  a system can win DER by under-splitting. JER (DIHARD-style) is the
  stricter companion metric if minor speakers matter.

**Practical / machine traps**

- HF parquet mirrors are shard-granular (hundreds of MB per shard): pulling
  a whole test mirror to use 4 files wastes time/disk on an M1. Stream rows
  and materialise only your pack. Verify per-file durations after
  materialising — mirror metadata has stale examples (VoxConverse card).
- 8 GB RAM: convert and store packs as 16-bit mono WAV on disk (115 MB/h);
  don't hold whole 60-min files plus features for many files in memory at
  once. One file at a time, results written per file (checkpointed runs).
- Google Drive dataset links (LibriCSS zip, MSDWild wavs) can rot or be
  permission-gated later; record file IDs/sizes in the pack README when you
  fetch them, and prefer the HF mirror where rights allow.

## 8. Sources (all checked 2026-12-11 unless noted)

Senko-internal (this repo, branch `bench/load-times`):
`evaluation/README.md`, `evaluation/evaluate.py`, `evaluation/senko_pipeline.py`,
`senko/diarizer.py` (1200 s switch; WAV validation; `_merge_segments`),
`README.md` (CAM++ English+Mandarin; no-overlap output statement).

HF API / dataset cards (fetched 2026-12-11):
`diarizers-community/voxconverse`, `diarizers-community/ami`,
`argmaxinc/aishell-4`, `argmaxinc/ali-meetings`, `argmaxinc/icsi-meetings`,
`argmaxinc/earnings21`, `argmaxinc/ava-avd`; HF dataset search for
dihard/libricss/msdwild/easycom/callhome/cn-celeb/voxceleb (2026-12-11).

Primary corpus pages:
- VoxConverse — https://www.robots.ox.ac.uk/~vgg/data/voxconverse/index.html
  (CC BY 4.0; video copyright with owners; debates/news chosen for overlap)
- AMI — https://groups.inf.ed.ac.uk/ami/corpus/ and …/overview.shtml
  (100 h, English, CC BY 4.0); AMI diarization setup
  https://github.com/pyannote/AMI-diarization-setup (reference derivation,
  dscore/md-eval links)
- OpenSLR SLR111 AISHELL-4 — https://www.openslr.org/111/ (CC BY-SA 4.0;
  211 sessions, 120 h, 4–8 speakers; test.tar.gz 5.2 GB)
- OpenSLR SLR119 AliMeeting — https://www.openslr.org/119/ (CC BY-SA 4.0;
  118.75 h; sessions 15–30 min, 2–4 speakers; Test_Ali.tar.gz 8.90 GB)
- OpenSLR SLR123 MagicData-RAMC — https://www.openslr.org/123/
  (CC BY-NC-ND 4.0; 180 h, 663 speakers; single 15 GB tar)
- OpenSLR SLR12 LibriSpeech — https://www.openslr.org/12/ (CC BY 4.0;
  test-clean 346 MB)
- OpenSLR SLR28 RIR/noise — https://www.openslr.org/28/ (Apache 2.0; 1.3 GB)
- LDC2001S97 (2000 NIST SRE) — https://catalog.ldc.upenn.edu/LDC2001S97
  (148.9 h, 10,328 files, 8-bit mu-law SPHERE)
- LDC2022S14 (Third DIHARD Challenge Evaluation) —
  https://catalog.ldc.upenn.edu/LDC2022S14 (≈33 h, EN+CMN, 16 kHz mono
  FLAC + RTTM + UEM, LDC fees). Dev set: LDC2022S12 (linked from that page)
- LDC97S62 Switchboard-1 — https://catalog.ldc.upenn.edu/LDC97S62
  (≈260 h, ~2,400 conversations, 543 speakers, 8 kHz 2-channel)
- LDC2004S13 + LDC2005S13 Fisher English Parts 1–2 —
  https://catalog.ldc.upenn.edu/LDC2004S13 ,
  https://catalog.ldc.upenn.edu/LDC2005S13 (≈1,960 h total, 11,699 calls
  up to 10 min, 2-channel 8 kHz)
- VoxCeleb — https://www.robots.ox.ac.uk/~vgg/data/voxceleb/
  (VC1 >150k utts/1,251 spk; VC2 >1M utts/6,112 spk; >2,000 h)
- LibriCSS code/data — https://github.com/chenzhuo1011/libri_css
  (dataprep.sh Google Drive zip; MIT code; LibriSpeech CC BY 4.0 note)
- MSDWild — https://github.com/X-LANCE/MSDWILD (RTTM on GitHub; wavs
  7.56 GB Google Drive; research-only notice). RTTM duration/speaker
  statistics in §2 computed from `rttms/all.rttm` on 2026-12-11.
- EasyCom — https://github.com/facebookresearch/EasyComDataset
  (CC BY-NC 4.0 LICENSE; 5 h 18 min HQ; ≈30-min sessions; Releases v1.0.0
  asset sizes ≈2.15 GB × 33, checked via GitHub API 2026-12-11)
- CALLHOME splits — https://github.com/BUTSpeechFIT/CALLHOME_sublists ;
  Kaldi recipe egs/callhome_diarization/v2 run.sh (SRE 2000 CALLHOME part)

Papers (arXiv abs pages / HTML checked 2026-12-11):
- DIHARD III: arXiv:2012.01477 (Table 1 sizes; 5–10 min files; dscore 1.0.1,
  no collar, overlap scored, DER+JER; LDC 16 kHz mono distribution)
- LibriCSS: arXiv:2001.11482 (10 h; 10 sessions × six 10-min mini-sessions;
  8 speakers/mini-session from 40 test-clean speakers; overlap 0–40%;
  7-ch array, loudspeaker replay)
- AISHELL-4: arXiv:2104.03603 (211 sessions/120 h; eval 20 sessions/12.72 h;
  4–8 speakers; eval overlap 9.31%)
- AliMeeting/M2MeT: arXiv:2110.07393 (≈120 h, 2–4 speakers/session,
  far 8-ch + near headset)
- MagicData-RAMC: arXiv:2203.16844 (351 conversations, avg 30.80 min,
  test 43/20.64 h, manual speaker-VAD timestamps, 16 kHz)
- Earnings-21: arXiv:2104.11348 (44 calls, 39 h 15 min; mixed sample rates)
- AVA-AVD: arXiv:2111.14448 (movies/docs/sitcoms; off-screen speakers)
- Ego4D: arXiv:2110.07058 (3,670 h corpus in the 2024 journal version)
- VoxConverse: Chung et al., Interspeech 2020, doi:10.21437/interspeech.2020-2337
  (via OpenAlex record, 2026-12-11)
- CN-Celeb: arXiv:1911.01799 (>130k utterances, 1,000 speakers, 11 genres —
  abstract); multi-genre version arXiv:2012.12468
- This American Life long-form benchmark: arXiv:2005.08072 (hour-long
  episodes; public-label availability not verified)
- ASR-corpus boundary-looseness warning: arXiv:2507.09226 (ASRU 2025)
- SDBench context: arXiv:2507.16136 (13-dataset suite, 2025)
- Scoring docs: https://pyannote.github.io/pyannote-metrics/reference.html
  (collar/skip_overlap defaults, UEM) — checked 2026-12-11
- pyannote benchmark table (adoption/comparison DERs, settings unstated):
  https://github.com/pyannote/pyannote-audio (README, checked 2026-12-11)

Not reached / not verified on 2026-12-11 (explicit gaps): ICSI upstream
corpus page (timeout/403 — stats/licence here rest on the HF mirror +
corpus size arithmetic, flagged in §1); `dihardchallenge.org` (DNS failure
from this machine — LDC catalogue + paper used instead); CN-Celeb official
download/licence route; Spotify podcast data (none found); VoxConverse
exact per-clip duration distribution (pack-audit step in §6 covers this);
LibriCSS zip-internal terms; AVA-AVD upstream licence.

_Method note: hourly byte arithmetic (16 kHz mono 16-bit = 115.2 MB/h
uncompressed) was used only to sanity-check HF dataset_info sizes against
paper hours; where they disagreed (multi-channel originals), the paper/
OpenSLR figures are quoted and the discrepancy is flagged rather than
resolved by guessing channel counts._
