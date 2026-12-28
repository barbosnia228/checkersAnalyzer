"""Орієнтація дошки (El. 3): гарантувати, що a1 -- ТЕМНЕ поле у лівому нижньому куті.

Два кроки (деталі: docs/TASKS_A.md, A7):
1. За кольором полів визначається поворот з точністю до 180 градусів
   (темна діагональ a1-h8 vs світла). Реалізовано: estimate_rotation_by_colors.
2. Неоднозначність 180 градусів знімається або конфігом (board.rotate_180),
   або за початковою позицією (білі шашки внизу). TODO(A): resolve_180_by_pieces.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..types import is_dark
from .homography import compute_homography, warp_board
from .segmentation import cell_bounds


def _mean_gray(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(g.mean())


def _corner_luma(warped: np.ndarray, r: int, c: int) -> float:
    """Яскравість «чистого» кольору клітинки: медіана по 4 малих ділянках біля КУТІВ клітинки (фігури там не стоять)."""
    size = warped.shape[0]
    x1, y1, x2, y2 = cell_bounds(r, c, size)
    cs = x2 - x1
    pad, ln = int(0.08 * cs), max(2, int(0.14 * cs))
    vals = []
    for (px, py) in ((x1 + pad, y1 + pad), (x2 - pad - ln, y1 + pad), (x1 + pad, y2 - pad - ln), (x2 - pad - ln, y2 - pad - ln)):
        vals.append(_mean_gray(warped[py : py + ln, px : px + ln]))
    return float(np.median(vals))


def dark_light_contrast(warped: np.ndarray) -> float:
    """Середня яскравість «світлих» мінус «темних» полів за нашою конвенцією.

    > 0  => поля з (r+c)%2==0 темніші за решту, тобто a1 темне (поворот правильний, з точністю до 180).
    Вимірюємо біля КУТІВ клітинок, бо в центрі темних клітинок стоять шашки (білі «світлять» темне поле).
    """
    dark, light = [], []
    for r in range(8):
        for c in range(8):
            (dark if is_dark(r, c) else light).append(_corner_luma(warped, r, c))
    return float(np.mean(light) - np.mean(dark))


def estimate_rotation_by_colors(frame: np.ndarray, corners, size: int = 800) -> int:
    """Повертає rotation (0 або 1) для compute_homography: який зсув кутів дає a1 темним.

    Увага: повертає 0 чи 1 (різниця 90 градусів). Поворот на 180 цим кроком не розрізнити.
    """
    best_k, best_score = 0, -np.inf
    for k in (0, 1):
        H = compute_homography(corners, size, rotation=k)
        score = dark_light_contrast(warp_board(frame, H, size))
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def _center_luma(warped: np.ndarray, r: int, c: int) -> float:
    size = warped.shape[0]
    x1, y1, x2, y2 = cell_bounds(r, c, size)
    cs = x2 - x1
    m = int(0.30 * cs)
    return _mean_gray(warped[y1 + m : y2 - m, x1 + m : x2 - m])


def white_black_row_bias(warped: np.ndarray, min_diff: float = 35.0) -> tuple[float, int]:
    """Чи білі фігури «нижче» за чорні на вигляді зверху (r=0 -- низ).

    Фігура на темній клітинці: центр яскравіший за кут клітинки -> біла; темніший -> чорна.
    Повертає (mean_r_black - mean_r_white, кількість фігур). Додатне значення => орієнтація правильна
    (білі ближче до ряду 1). Від'ємне => вигляд треба повернути на 180 градусів.
    """
    rw, rb = [], []
    for r in range(8):
        for c in range(8):
            if not is_dark(r, c):
                continue
            d = _center_luma(warped, r, c) - _corner_luma(warped, r, c)
            if d > min_diff:
                rw.append(r)
            elif d < -min_diff:
                rb.append(r)
    if not rw or not rb:
        return 0.0, len(rw) + len(rb)
    return float(np.mean(rb) - np.mean(rw)), len(rw) + len(rb)


def resolve_180_by_pieces(warped_views) -> tuple[bool, float]:
    """Рішення про поворот на 180 градусів за одним або кількома виглядами (голосування, ваги = к-сть фігур).

    Повертає (flip, strength): flip=True -- повернути на 180; strength -- модуль середнього зміщення в рядах
    (близько 0 => розв'язати не вдалося, тоді покладайтесь на config board.rotate_180).
    Припущення: білі грають «знизу» (ряд 1); це правильно і на початку партії, і в середньому по ходу партії.
    """
    if isinstance(warped_views, np.ndarray):
        warped_views = [warped_views]
    num = den = 0.0
    for w in warped_views:
        bias, n = white_black_row_bias(w)
        num += bias * n
        den += n
    if den == 0:
        return False, 0.0
    mean_bias = num / den
    return mean_bias < 0, abs(mean_bias)
