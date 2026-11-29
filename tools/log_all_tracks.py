"""Save tracks from every clip in a folder, ready for training (one command instead of one per clip).

    python tools/log_all_tracks.py                      # all clips in data/samples/, frame ~15 m wide
    python tools/log_all_tracks.py --folder data/samples --approx 15 --stride 2
Then:  python train_motion.py --real "logs/tracks/*.jsonl" --history 1 --horizon 3
"""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="data/samples")
    ap.add_argument("--approx", type=float, default=15.0, help="frame width in metres (uncalibrated clips)")
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    clips = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv"))
    if not clips:
        raise SystemExit(f"No videos in {args.folder}/")
    for i, clip in enumerate(clips, 1):
        print(f"[{i}/{len(clips)}] {clip.name}")
        subprocess.run([sys.executable, "run_camera.py", "--source", str(clip), "--approx", str(args.approx),
                        "--stride", str(args.stride), "--headless", "--log-tracks"], check=False)
    print('Done. Next: python train_motion.py --real "logs/tracks/*.jsonl" --history 1 --horizon 3')


if __name__ == "__main__":
    main()
