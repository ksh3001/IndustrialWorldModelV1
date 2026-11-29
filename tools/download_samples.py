"""Download selected clips from the factory CCTV dataset on Hugging Face.

    pip install huggingface_hub
    python tools/download_samples.py                    # 10 per class from 4 classes -> data/samples/
    python tools/download_samples.py --per-class 15 --min-seconds 8
    python tools/download_samples.py --list             # just show what's available, download nothing

Dataset: Voxel51/Safe_and_Unsafe_Behaviours (CC BY 4.0, credit in data/samples/README.md).
It is in FiftyOne format: the class of each clip is stored in a samples file, not in the file
names, so this script reads the labels first and downloads only the clips you ask for.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

REPO = "Voxel51/Safe_and_Unsafe_Behaviours"
DEFAULT_CLASSES = ["Safe Carrying", "Carrying Overload with Forklift", "Safe Walkway", "Safe Walkway Violation"]


def label_of(sample: dict) -> str | None:
    for key in ("ground_truth", "label", "classification"):
        v = sample.get(key)
        if isinstance(v, dict) and v.get("label"):
            return str(v["label"])
        if isinstance(v, str):
            return v
    return None


def duration_of(sample: dict) -> float | None:
    md = sample.get("metadata") or {}
    for key in ("duration", "duration_s"):
        if md.get(key):
            return float(md[key])
    if md.get("total_frame_count") and md.get("frame_rate"):
        return float(md["total_frame_count"]) / float(md["frame_rate"])
    return None


def norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES)
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--min-seconds", type=float, default=7.0, help="skip shorter clips (if durations are known)")
    ap.add_argument("--out", default="data/samples")
    ap.add_argument("--list", action="store_true", help="only list classes and counts")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError:
        raise SystemExit("Run: pip install huggingface_hub")

    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    videos = [f for f in files if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))]
    meta_files = [f for f in files if f.lower().endswith(".json") and "samples" in f.lower()] or \
                 [f for f in files if f.lower().endswith(".json")]
    print(f"{REPO}: {len(videos)} videos, metadata: {meta_files[:3]}")

    samples = []
    for mf in meta_files:
        data = json.loads(Path(hf_hub_download(REPO, mf, repo_type="dataset")).read_text(encoding="utf-8"))
        rows = data.get("samples", data) if isinstance(data, dict) else data
        if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "filepath" in rows[0]:
            samples = rows
            break
    if not samples:
        raise SystemExit("Couldn't find the labels file. Open the dataset's 'Files and versions' tab, "
                         "and send a screenshot so the script can be adjusted.")

    by_class = defaultdict(list)
    for s in samples:
        lab = label_of(s)
        if lab:
            by_class[lab].append(s)
    print("\nClasses in the dataset:")
    for lab, rows in sorted(by_class.items()):
        durs = [d for d in (duration_of(r) for r in rows) if d]
        long_ = sum(d >= args.min_seconds for d in durs)
        print(f"  {lab:35s} {len(rows):4d} clips" + (f"  ({long_} are >= {args.min_seconds:g} s)" if durs else ""))
    if args.list:
        return

    wanted = {norm(c): c for c in args.classes}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    got = Counter()
    index = []
    for lab, rows in by_class.items():
        if norm(lab) not in wanted:
            continue
        rows = [r for r in rows if (duration_of(r) or args.min_seconds) >= args.min_seconds]
        rows.sort(key=lambda r: -(duration_of(r) or 0))  # longest first: more training windows
        pick = rows[: args.per_class * 2]
        rng.shuffle(pick)
        for r in pick[: args.per_class]:
            src = r["filepath"].replace("\\", "/")
            src = next((v for v in videos if v.endswith(src) or src.endswith(v)), src)
            name = f"{norm(lab)[:24]}_{got[lab] + 1:02d}{Path(src).suffix}"
            try:
                local = hf_hub_download(REPO, src, repo_type="dataset")
            except Exception as e:
                print(f"  skip {src}: {e.__class__.__name__}")
                continue
            shutil.copy(local, out / name)
            got[lab] += 1
            dur = duration_of(r)
            index.append((name, lab, dur))
            print(f"  {name}  <- {src}" + (f"  ({dur:.0f} s)" if dur else ""))

    with open(out / "clips.csv", "w", encoding="utf-8") as f:
        f.write("file,class,seconds\n")
        for name, lab, dur in index:
            f.write(f"{name},{lab},{'' if dur is None else round(dur, 1)}\n")
    print(f"\nDownloaded {sum(got.values())} clips to {out}/ (list in {out}/clips.csv).")
    print('Next: python run_camera.py --source data/samples/<clip>.mp4 --approx 15 --headless --log-tracks')


if __name__ == "__main__":
    main()
