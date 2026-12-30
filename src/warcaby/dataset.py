"""Датасет для модуля B (A12): поділ ЗА ПАРТІЯМИ та збирання у структуру YOLO.

Конвенції (див. docs/ANNOTATION.md):
  кадри   data/frames/<game>/<game>_<frame:06d>.jpg
  розмітка data/annotations/<game>/<game>_<frame:06d>.txt   (YOLO: class xc yc w h, нормовано 0..1)
  класи   0 white_man, 1 white_king, 2 black_man, 3 black_king
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

CLASSES = ["white_man", "white_king", "black_man", "black_king"]
SPLITS = ("train", "val", "test")


def game_of(filename: str) -> str:
    """'game01_000120.jpg' -> 'game01' (ім'я партії = усе до останнього '_')."""
    return Path(filename).stem.rsplit("_", 1)[0]


def split_games(games, ratios=(0.6, 0.2, 0.2), seed: int = 0, overrides: dict | None = None) -> dict[str, list[str]]:
    """Детермінований поділ партій на train/val/test. overrides={'test': ['own_game1']} -- зафіксувати вручну
    (напр. власні партії -- у test). При >= 3 партіях у val і test потрапляє щонайменше по одній."""
    games = sorted(set(games))
    out: dict[str, list[str]] = {s: [] for s in SPLITS}
    for split, names in (overrides or {}).items():
        if split not in out:
            raise ValueError(f"nieznany split: {split}")
        for g in names:
            if g in games:
                out[split].append(g)
    fixed = {g for v in out.values() for g in v}
    if len(fixed) != sum(len(v) for v in out.values()):
        raise ValueError("ta sama partia w kilku splitach (overrides)")
    rest = [g for g in games if g not in fixed]
    random.Random(seed).shuffle(rest)
    n = len(games)
    want = {s: round(ratios[i] * n) for i, s in enumerate(SPLITS)}
    if n >= 3:
        for s in ("val", "test"):
            want[s] = max(1, want[s])
    for s in ("test", "val"):                      # спочатку добираємо val/test, решта -- train
        while len(out[s]) < want[s] and len(rest) > 1:
            out[s].append(rest.pop())
    out["train"] += rest
    return {s: sorted(v) for s, v in out.items()}


def check_no_leak(split: dict[str, list[str]]) -> None:
    seen: dict[str, str] = {}
    for s, games in split.items():
        for g in games:
            if g in seen:
                raise ValueError(f"WYCIEK: partia {g} jest i w {seen[g]}, i w {s}")
            seen[g] = s


def save_split(split: dict, path: str = "data/splits.json") -> None:
    check_no_leak(split)
    Path(path).write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")


def load_split(path: str = "data/splits.json") -> dict[str, list[str]]:
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    check_no_leak(split)
    return split


def validate_label_file(path: str | Path, n_classes: int = len(CLASSES)) -> list[str]:
    """Повертає список проблем у файлі розмітки YOLO (порожній список = OK)."""
    problems = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            problems.append(f"{path}:{i}: oczekiwano 5 liczb, jest {len(parts)}")
            continue
        try:
            cls = int(parts[0])
            vals = [float(x) for x in parts[1:]]
        except ValueError:
            problems.append(f"{path}:{i}: nie liczba")
            continue
        if not 0 <= cls < n_classes:
            problems.append(f"{path}:{i}: klasa {cls} poza 0..{n_classes - 1}")
        if any(not 0.0 <= v <= 1.0 for v in vals) or vals[2] <= 0 or vals[3] <= 0:
            problems.append(f"{path}:{i}: wartości poza 0..1 lub zerowy rozmiar")
    return problems


def find_labeled(frames_dir: str = "data/frames", ann_dir: str = "data/annotations") -> dict[str, list[Path]]:
    """{game: [шляхи до jpg, для яких є .txt розмітка]}."""
    out: dict[str, list[Path]] = {}
    for img in sorted(Path(frames_dir).glob("*/*.jpg")):
        game = game_of(img.name)
        if (Path(ann_dir) / game / (img.stem + ".txt")).exists():
            out.setdefault(game, []).append(img)
    return out


def build_yolo_dataset(split: dict[str, list[str]], frames_dir: str = "data/frames", ann_dir: str = "data/annotations",
                       out_dir: str = "data/yolo") -> dict:
    """Скопіювати розмічені кадри у data/yolo/{train,val,test}/{images,labels} + dataset.yaml.
    Повертає статистику (кадри й екземпляри по класах на спліт). Кидає помилку при некоректній розмітці."""
    check_no_leak(split)
    labeled = find_labeled(frames_dir, ann_dir)
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    stats: dict = {s: {"frames": 0, "instances": [0] * len(CLASSES)} for s in SPLITS}
    problems: list[str] = []
    for s in SPLITS:
        (out / s / "images").mkdir(parents=True)
        (out / s / "labels").mkdir(parents=True)
        for g in split.get(s, []):
            for img in labeled.get(g, []):
                lab = Path(ann_dir) / g / (img.stem + ".txt")
                problems += validate_label_file(lab)
                shutil.copy2(img, out / s / "images" / img.name)
                shutil.copy2(lab, out / s / "labels" / lab.name)
                stats[s]["frames"] += 1
                for ln in lab.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        stats[s]["instances"][int(ln.split()[0])] += 1
    if problems:
        raise ValueError("Błędy w etykietach:\n" + "\n".join(problems[:20]))
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n{names}\n",
        encoding="utf-8",
    )
    return stats
