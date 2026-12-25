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
from .segmentation import cell_image


def _mean_gray(img: np.ndarray) -> float:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(g.mean())


def dark_light_contrast(warped: np.ndarray) -> float:
    """Середня яскравість «світлих» мінус «темних» полів за нашою конвенцією.

    > 0  => поля з (r+c)%2==0 темніші за решту, тобто a1 темне (поворот правильний, з точністю до 180).
    """
    dark, light = [], []
    for r in range(8):
        for c in range(8):
            # центральна частина клітинки: щоб не впливали шашки по краях і лінії сітки
            patch = cell_image(warped, r, c, margin=0.30)
            (dark if is_dark(r, c) else light).append(_mean_gray(patch))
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


def resolve_180_by_pieces(warped: np.ndarray) -> bool:
    """TODO(A7): True, якщо вигляд треба повернути на 180 градусів.

    Ідея: на ПОЧАТКУ партії білі шашки займають ряди 1-3 (низ вигляду). Порівняти середню
    яскравість «фігур» у нижніх трьох рядах і верхніх трьох. Альтернатива: підписи A-H/1-8
    на дошці або явний параметр board.rotate_180 у конфігу.
    """
    raise NotImplementedError("Використовуйте config.board.rotate_180, поки не реалізовано")
