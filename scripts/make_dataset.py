"""Поділ партій на train/val/test і збирання датасету YOLO (A12).

  python scripts/make_dataset.py                     # за наявними розміченими кадрами
  python scripts/make_dataset.py --test own01 own02  # зафіксувати власні партії у test
  python scripts/make_dataset.py --check             # лише перевірити розмітку, нічого не збирати

Результат: data/splits.json (внести список у data/README.md) і data/yolo/ з dataset.yaml.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from warcaby import dataset as ds  # noqa: E402


def main():
    if hasattr(sys.stdout, "reconfigure"):          # Windows (cp1251): польські літери в виводі
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="data/frames")
    ap.add_argument("--ann", default="data/annotations")
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test", nargs="*", default=[], help="партії, що ОБОВ'ЯЗКОВО йдуть у test")
    ap.add_argument("--val", nargs="*", default=[])
    ap.add_argument("--keep-split", action="store_true", help="взяти data/splits.json, не перемішувати")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()

    labeled = ds.find_labeled(a.frames, a.ann)
    if not labeled:
        sys.exit("Brak oznaczonych klatek (potrzebne: data/frames/<game>/*.jpg + data/annotations/<game>/*.txt)")
    problems = [p for g in labeled.values() for img in g
                for p in ds.validate_label_file(Path(a.ann) / ds.game_of(img.name) / (img.stem + ".txt"))]
    print("partie:", {g: len(v) for g, v in labeled.items()})
    if problems:
        sys.exit("Błędy w etykietach:\n" + "\n".join(problems[:20]))
    if a.check:
        print("etykiety OK")
        return
    if a.keep_split and Path("data/splits.json").exists():
        split = ds.load_split()
    else:
        split = ds.split_games(labeled, seed=a.seed, overrides={"test": a.test, "val": a.val})
        ds.save_split(split)
    print("split:", split)
    print(ds.build_yolo_dataset(split, a.frames, a.ann, a.out))


if __name__ == "__main__":
    main()
