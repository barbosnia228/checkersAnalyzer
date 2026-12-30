"""A9: ручний еталон кутів + оцінка точності автопошуку (для таблиці й рисунків звіту).

  1) розмітка (клік по 4 кутах СІТКИ 8x8 на кожному кадрі; Enter -- далі, Backspace -- скасувати клік, Esc -- зупинитись і зберегти):
       python scripts/eval_corners.py annotate data/frames --n 50
  2) оцінка:
       python scripts/eval_corners.py eval --out outputs/eval_corners

Еталон: data/annotations/corners_gt.json  {"<game>/<файл>.jpg": [[x,y]*4]}.
Метрики: похибка кута (px) і у частках клітинки (макс. по 4 кутах), частка кадрів з похибкою < 0.25 клітинки
(кадри, де кутів не знайдено, рахуються як невдача), час на кадр, розбивка по відео.
Вихід: results.csv, summary.txt, hist_error.png.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from warcaby.board_localization.corners import detect_corners_contours, pick_corners_manually  # noqa: E402
from warcaby.board_localization.homography import order_corners  # noqa: E402

GT = "data/annotations/corners_gt.json"


def load_gt(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def cmd_annotate(a):
    root = Path(a.frames)
    imgs = sorted(root.glob("*/*.jpg"))
    if not imgs:
        sys.exit(f"Brak klatek w {root}/<game>/*.jpg")
    gt = load_gt(a.gt)
    k = max(1, len(imgs) // a.n)
    todo = [p for p in imgs[::k][: a.n] if str(p.relative_to(root)) not in gt]
    print(f"do oznaczenia: {len(todo)} (już jest {len(gt)})")
    Path(a.gt).parent.mkdir(parents=True, exist_ok=True)
    try:
        for i, p in enumerate(todo, 1):
            img = cv2.imread(str(p))
            print(f"[{i}/{len(todo)}] {p.name}")
            gt[str(p.relative_to(root))] = pick_corners_manually(img).tolist()
            Path(a.gt).write_text(json.dumps(gt, indent=1), encoding="utf-8")
    except KeyboardInterrupt:
        print("przerwano -- zapisane:", len(gt))
    Path(a.gt).write_text(json.dumps(gt, indent=1), encoding="utf-8")


def evaluate(gt, root, thr_cell=0.25):
    rows = []
    for rel, pts in gt.items():
        rel = rel.replace("\\", "/")                  # Windows: ключі з '\\' -> '/', інакше «партія» = назва файлу
        img = cv2.imread(str(Path(root) / rel))
        if img is None:
            continue
        true = order_corners(pts)
        t0 = time.perf_counter()
        found, conf = detect_corners_contours(img)
        ms = (time.perf_counter() - t0) * 1000
        side = np.mean([np.linalg.norm(true[i] - true[(i + 1) % 4]) for i in range(4)])
        cell = side / 8
        row = {"file": rel, "game": rel.split("/")[0], "found": found is not None, "ms": ms, "conf": conf, "cell_px": cell}
        if found is not None:
            e = np.linalg.norm(order_corners(found) - true, axis=1)
            row.update(mean_px=e.mean(), max_px=e.max(), max_cell=e.max() / cell)
        rows.append(row)
    return rows


def summarize(rows, thr_cell=0.25):
    n = len(rows)
    ok = [r for r in rows if r["found"]]
    good = [r for r in ok if r["max_cell"] < thr_cell]
    lines = [f"klatek: {n} | znaleziono: {len(ok)} ({100*len(ok)/max(n,1):.1f}%)",
             f"dokładne (max błąd rogu < {thr_cell} komórki): {len(good)}/{n} = {100*len(good)/max(n,1):.1f}%"]
    if ok:
        mp = np.array([r["mean_px"] for r in ok]); xp = np.array([r["max_px"] for r in ok])
        mc = np.array([r["max_cell"] for r in ok])
        lines += [f"błąd średni: {mp.mean():.2f} px | maksymalny rogu: mediana {np.median(xp):.2f}, max {xp.max():.2f} px",
                  f"błąd maks. w komórkach: mediana {np.median(mc):.3f}, 95 percentyl {np.percentile(mc,95):.3f}, max {mc.max():.3f}",
                  f"czas: średnio {np.mean([r['ms'] for r in rows]):.0f} ms/klatkę"]
    lines.append("\nwg wideo:")
    for g in sorted({r["game"] for r in rows}):
        rg = [r for r in rows if r["game"] == g]
        gg = [r for r in rg if r["found"] and r["max_cell"] < thr_cell]
        lines.append(f"  {g}: {len(gg)}/{len(rg)} dokładnych")
    nf = [r["file"] for r in rows if not r["found"]]
    inacc = [f'{r["file"]} (błąd {r["max_cell"]:.2f} komórki)' for r in rows if r["found"] and r["max_cell"] >= thr_cell]
    if nf:
        lines.append("\nNIE ZNALEZIONO (materiał do Dyskusji):\n  " + "\n  ".join(nf))
    if inacc:
        lines.append("\nZNALEZIONO, ALE NIEDOKŁADNIE:\n  " + "\n  ".join(inacc))
    return "\n".join(lines)


def cmd_eval(a):
    gt = load_gt(a.gt)
    if not gt:
        sys.exit(f"Brak wzorca {a.gt}. Najpierw: annotate")
    rows = evaluate(gt, a.frames)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import csv
    keys = ["file", "game", "found", "conf", "ms", "cell_px", "mean_px", "max_px", "max_cell"]
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    text = summarize(rows)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    vals = [r["max_cell"] for r in rows if r["found"]]
    if vals:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(6, 3.5))
        plt.hist(vals, bins=20)
        plt.axvline(0.25, color="r", ls="--", label="próg 0.25 komórki")
        plt.xlabel("maksymalny błąd rogu [komórki]")
        plt.ylabel("liczba klatek")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out / "hist_error.png", dpi=200)
    print(f"\nzapisano: {out}/results.csv, summary.txt, hist_error.png")


def main():
    if hasattr(sys.stdout, "reconfigure"):          # Windows (cp1251): польські літери в виводі
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("annotate")
    an.add_argument("frames", nargs="?", default="data/frames")
    an.add_argument("--n", type=int, default=50)
    an.add_argument("--gt", default=GT)
    ev = sub.add_parser("eval")
    ev.add_argument("--frames", default="data/frames")
    ev.add_argument("--gt", default=GT)
    ev.add_argument("--out", default="outputs/eval_corners")
    a = ap.parse_args()
    cmd_annotate(a) if a.cmd == "annotate" else cmd_eval(a)


if __name__ == "__main__":
    main()
