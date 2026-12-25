"""Нарізати кадри з відео для розмітки датасету (модуль B).

  python scripts/extract_frames.py data/raw_videos/game01.mp4 --step 15 --out data/frames/game01

Іменування: <game>_<frame:06d>.jpg -- ім'я партії в назві потрібне для поділу train/val/test ЗА ПАРТІЯМИ.
"""

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from warcaby.video_io import iter_frames  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--step", type=int, default=15)
    ap.add_argument("--out", default=None)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    a = ap.parse_args()

    game = Path(a.video).stem
    out = Path(a.out or f"data/frames/{game}")
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for fr in iter_frames(a.video, a.step, a.start, a.end):
        cv2.imwrite(str(out / f"{game}_{fr.index:06d}.jpg"), fr.image)
        n += 1
    print(f"Zapisano {n} klatek -> {out}")


if __name__ == "__main__":
    main()
