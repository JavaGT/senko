#!/usr/bin/env python3
"""Cold-load bench: fresh-process import / construct / first-result timing.

Each run is a subprocess (import and lazy load are once-per-process).
Records a JSON receipt with the machine load average at run time so
contended numbers are never mistaken for regressions. Use ratios
against a stored receipt, not absolute seconds, as the gate.

Usage:
  python scripts/bench-cold-load.py --wav clip-16k-mono.wav [--repeats 3]
      [--out receipt.json] [--strict-load]
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time


def child_main(wav_path, warmup):
    start = time.perf_counter()
    import senko
    import_s = time.perf_counter() - start

    start = time.perf_counter()
    diarizer = senko.Diarizer(device="coreml" if sys.platform == "darwin" else "auto",
                              warmup=warmup, quiet=True)
    construct_s = time.perf_counter() - start

    start = time.perf_counter()
    result = diarizer.diarize(wav_path, generate_colors=False)
    first_s = time.perf_counter() - start

    print(json.dumps({
        "import_s": round(import_s, 3),
        "construct_s": round(construct_s, 3),
        "first_diarize_s": round(first_s, 3),
        "speakers": result.get("merged_speakers_detected") if result else 0,
        "timing_stats": result.get("timing_stats") if result else {},
        "senko_file": senko.__file__,
    }))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", required=True, help="16kHz mono 16-bit WAV with speech")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="bench-cold-load-receipt.json")
    parser.add_argument("--strict-load", action="store_true",
                        help="skip runs while load average exceeds CPU count")
    args = parser.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root,
                                 capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        git_sha = None

    runs = []
    for warmup in (True, False):
        for repeat in range(args.repeats):
            load1 = os.getloadavg()[0]
            cores = os.cpu_count() or 1
            if args.strict_load and load1 > cores:
                runs.append({"warmup": warmup, "repeat": repeat, "skipped": True,
                             "load1": round(load1, 2), "cores": cores})
                print(f"warmup={warmup} repeat={repeat}: SKIPPED load {load1:.1f} > cores {cores}")
                continue
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--child", args.wav, str(warmup)],
                cwd=repo_root, capture_output=True, text=True, timeout=900)
            if proc.returncode != 0:
                runs.append({"warmup": warmup, "repeat": repeat, "error": proc.stderr[-500:]})
                print(f"warmup={warmup} repeat={repeat}: ERROR\n{proc.stderr[-500:]}")
                continue
            measured = json.loads(proc.stdout.strip().splitlines()[-1])
            measured.update({"warmup": warmup, "repeat": repeat,
                             "load1": round(load1, 2), "cores": cores,
                             "load_after": round(os.getloadavg()[0], 2)})
            runs.append(measured)
            print(f"warmup={warmup} repeat={repeat}: import={measured['import_s']}s "
                  f"construct={measured['construct_s']}s first={measured['first_diarize_s']}s "
                  f"speakers={measured['speakers']} load1={load1:.1f}")

    receipt = {
        "git_sha": git_sha,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "wav": os.path.abspath(args.wav),
        "runs": runs,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)
    print(f"receipt written to {args.out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child_main(sys.argv[2], sys.argv[3] == "True")
    else:
        main()
