"""Сегментація дошки на поля (El. 3) + прив'язка точок до полів."""

from __future__ import annotations

import numpy as np

from ..types import is_dark, square_name
from .homography import project_points


def cell_size(size: int) -> int:
    return size // 8


def cell_bounds(r: int, c: int, size: int = 800) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) клітинки (r, c) на вигляді зверху (білі знизу)."""
    cs = cell_size(size)
    x1 = c * cs
    y1 = (7 - r) * cs
    return x1, y1, x1 + cs, y1 + cs


def cell_image(warped: np.ndarray, r: int, c: int, margin: float = 0.0) -> np.ndarray:
    """Вирізати клітинку. margin -- частка сторони, яку відрізати з кожного боку (0..0.4)."""
    size = warped.shape[0]
    x1, y1, x2, y2 = cell_bounds(r, c, size)
    m = int((x2 - x1) * margin)
    return warped[y1 + m : y2 - m, x1 + m : x2 - m]


def iter_dark_squares():
    """Усі 32 темні поля: (r, c, 'a1')."""
    for r in range(8):
        for c in range(8):
            if is_dark(r, c):
                yield r, c, square_name(r, c)


def warped_point_to_square(x: float, y: float, size: int = 800) -> tuple[int, int] | None:
    """Піксель вигляду зверху -> (r, c); None, якщо поза дошкою."""
    if not (0 <= x < size and 0 <= y < size):
        return None
    cs = cell_size(size)
    return 7 - int(y // cs), int(x // cs)


def image_point_to_square(H: np.ndarray, pt, size: int = 800) -> tuple[int, int] | None:
    """Точка оригінального кадру -> (r, c).

    ВАЖЛИВО для модуля B: для фігури передавайте НИЖНЮ СЕРЕДИНУ bbox (основу фігури),
    а не центр, інакше при косому куті камери фігура «зсувається» на сусіднє поле.
    """
    x, y = project_points(H, [pt])[0]
    return warped_point_to_square(float(x), float(y), size)
