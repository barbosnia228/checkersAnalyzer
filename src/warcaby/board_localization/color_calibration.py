"""Калібрування кольору й світла (тлумачення 3 пункту «Kalibracja kamery», див. docs/REPORT_OUTLINE.md).

Ідея: на початку партії позиція ВІДОМА (білі на рядах 1-3, чорні на рядах 6-8, ряди 4-5 порожні).
Тому з першого кадру можна виміряти, як у ЦЬОМУ відео виглядають: темне поле, світле поле,
біла шашка, чорна шашка, -- і підібрати порогів для класичного детектора (модуль B) та
нормалізувати баланс білого. Це «калібрування» під конкретні кольори й освітлення відео.

Вимога до входу: вигляд зверху ПІСЛЯ орієнтації (a1 темне, білі знизу), перший кадр = початкова позиція.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..types import is_dark
from .segmentation import cell_image


def gray_world_balance(img: np.ndarray) -> np.ndarray:
    """Баланс білого за гіпотезою «сірого світу»: вирівнює середні значення каналів B, G, R."""
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)
    gain = means.mean() / np.maximum(means, 1e-6)
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def _median_color(patches: list[np.ndarray]) -> tuple[float, float, float]:
    pix = np.concatenate([p.reshape(-1, 3) for p in patches], axis=0)
    return tuple(float(x) for x in np.median(pix, axis=0))


def _luma(bgr) -> float:
    b, g, r = bgr
    return 0.114 * b + 0.587 * g + 0.299 * r


def calibrate_colors(warped: np.ndarray, margin: float = 0.30, grid=None) -> dict | None:
    """Виміряти еталонні кольори з початкової позиції.

    Повертає dict:
      dark_square, light_square, white_piece, black_piece -- медіанні BGR
      thr_piece_vs_square_* та thr_white_black -- пороги яскравості (середини між класами)
    або None, якщо кадр не схожий на початкову позицію (недостатній контраст між класами).
    grid -- очікувана розстановка (8x8), якщо партія стартує НЕ зі стандартної позиції (FEN у PDN).
    Без grid береться стандартна: білі на рядах 1-3, чорні на 6-8.
    """
    dark_sq, light_sq, white_p, black_p = [], [], [], []
    for r in range(8):
        for c in range(8):
            patch = cell_image(warped, r, c, margin=margin)
            piece = grid[r][c] if grid is not None else None
            if grid is not None:
                if not is_dark(r, c):
                    if r in (3, 4):
                        light_sq.append(patch)
                elif piece in ("w", "W"):
                    white_p.append(patch)
                elif piece in ("b", "B"):
                    black_p.append(patch)
                elif r in (3, 4):                 # порожнє темне поле в середніх рядах
                    dark_sq.append(patch)
            elif r in (3, 4):                     # порожні ряди стандартної позиції
                (dark_sq if is_dark(r, c) else light_sq).append(patch)
            elif is_dark(r, c) and r <= 2:
                white_p.append(patch)
            elif is_dark(r, c) and r >= 5:
                black_p.append(patch)
    if not (dark_sq and light_sq and white_p and black_p):
        return None
    ref = {
        "dark_square": _median_color(dark_sq),
        "light_square": _median_color(light_sq),
        "white_piece": _median_color(white_p),
        "black_piece": _median_color(black_p),
    }
    lw, lb = _luma(ref["white_piece"]), _luma(ref["black_piece"])
    ld, ll = _luma(ref["dark_square"]), _luma(ref["light_square"])
    if lw - lb < 40 or ll - ld < 15:          # санітарна перевірка: це справді початкова позиція?
        return None
    ref["thr_white_black"] = (lw + lb) / 2     # вище -- біла фігура, нижче -- чорна
    ref["thr_dark_light"] = (ld + ll) / 2      # поділ темне/світле поле
    return ref
