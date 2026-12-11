"""Resident Senko worker: load the Diarizer ONCE, diarize many files.

Why: model loading dominates a cold per-file run (the embedding model
load alone is budgets of seconds; see LOADTIME-NOTES.md), while actual
diarization of a short clip is ~0.1s. Batch/resident callers should pay
the load once and amortize it across files -- that is what this module
does, in-package, so callers do not need their own persistent-process
wrapper.

Protocol (``python -m senko.resident`` or the ``senko-resident``
console script):
  stdin:  one WAV path per line (blank lines ignored), 16 kHz mono
          16-bit WAV as required by Diarizer.diarize().
  stdout: one JSON object per input line:
            {"path": ..., "ok": true, "elapsed_s": ...,
             "speakers_detected": N, "merged_speakers_detected": N,
             "merged_segments": [...], "raw_segments": [...],
             "speaker_centroids": {SPEAKER_xx: [floats]},
             "vad": [[start, end], ...], "timing_stats": {...}}
          or {"path": ..., "ok": false, "error": "..."} on per-file
          failure (the worker stays up).
  First stdout line is a ready handshake:
            {"ready": true, "load_s": <seconds spent loading>}

Quit with EOF on stdin (Ctrl-D). One Diarizer instance serves one
stream; run one worker process per machine/stream.
"""
import argparse
import json
import sys
import time


def _jsonable_centroids(centroids):
    return {k: [float(x) for x in v] for k, v in (centroids or {}).items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Resident Senko diarization worker (load once, diarize many files)")
    parser.add_argument("--device", default="auto", help="Diarizer device: auto/cuda/coreml/cpu (default: auto)")
    parser.add_argument("--warmup", action="store_true",
                        help="Warm up at startup (slower start, faster first file). "
                             "The model is always fully loaded before the ready handshake.")
    args = parser.parse_args(argv)

    import senko

    t0 = time.perf_counter()
    diarizer = senko.Diarizer(device=args.device, warmup=args.warmup, quiet=True)
    # Honest ready signal: pay the (lazy) embedding-model load now,
    # once, instead of inside the first file's latency.
    diarizer._ensure_loaded()
    print(json.dumps({"ready": True, "load_s": round(time.perf_counter() - t0, 3)}), flush=True)

    for line in sys.stdin:
        path = line.strip()
        if not path:
            continue
        t0 = time.perf_counter()
        try:
            result = diarizer.diarize(path, generate_colors=False)
            if result is None:
                print(json.dumps({
                    "path": path, "ok": True,
                    "elapsed_s": round(time.perf_counter() - t0, 3),
                    "speakers_detected": 0, "merged_speakers_detected": 0,
                    "merged_segments": [], "raw_segments": [],
                    "speaker_centroids": {}, "vad": [], "timing_stats": {},
                }), flush=True)
                continue
            print(json.dumps({
                "path": path, "ok": True,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "speakers_detected": result.get("raw_speakers_detected"),
                "merged_speakers_detected": result.get("merged_speakers_detected"),
                "merged_segments": result.get("merged_segments"),
                "raw_segments": result.get("raw_segments"),
                "speaker_centroids": _jsonable_centroids(result.get("speaker_centroids")),
                "vad": [list(v) for v in result.get("vad") or []],
                "timing_stats": result.get("timing_stats"),
            }), flush=True)
        except Exception as exc:  # noqa: BLE001 - worker must stay up
            print(json.dumps({
                "path": path, "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
