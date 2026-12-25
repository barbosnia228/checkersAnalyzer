"""El. 10: Ocena skuteczności -- precision, recall, F1 (модуль B; решта модулів можуть використовувати)."""

from __future__ import annotations

from collections import Counter

from ..types import PIECE_SYMBOLS, is_dark


def per_class_prf(true_grids, pred_grids, labels=PIECE_SYMBOLS) -> dict:
    """Precision / recall / F1 по кожному класу поля (враховуються лише ТЕМНІ клітинки).

    true_grids, pred_grids -- списки 8x8 однакової довжини.
    Повертає {label: {"precision":..,"recall":..,"f1":..,"support":..}, "accuracy": .., "board_exact": ..}
    board_exact -- частка кадрів, де вся дошка розпізнана без жодної помилки (найсуворіша метрика).
    """
    tp, fp, fn = Counter(), Counter(), Counter()
    total = correct = exact = 0
    for t, p in zip(true_grids, pred_grids):
        frame_ok = True
        for r in range(8):
            for c in range(8):
                if not is_dark(r, c):
                    continue
                total += 1
                if t[r][c] == p[r][c]:
                    tp[t[r][c]] += 1
                    correct += 1
                else:
                    fn[t[r][c]] += 1
                    fp[p[r][c]] += 1
                    frame_ok = False
        exact += frame_ok
    out: dict = {}
    for lab in labels:
        prec = tp[lab] / (tp[lab] + fp[lab]) if tp[lab] + fp[lab] else 0.0
        rec = tp[lab] / (tp[lab] + fn[lab]) if tp[lab] + fn[lab] else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[lab] = {"precision": prec, "recall": rec, "f1": f1, "support": tp[lab] + fn[lab]}
    n = max(len(true_grids), 1)
    out["accuracy"] = correct / total if total else 0.0
    out["board_exact"] = exact / n
    return out
