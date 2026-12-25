"""Генератор синтетичної дошки для тестів (спільний для всіх: B, C теж можуть користуватись)."""

from __future__ import annotations

import cv2
import numpy as np

from warcaby.types import BLACK_KING, BLACK_MAN, WHITE_KING, WHITE_MAN, is_dark

DARK = (60, 100, 140)     # BGR, коричневе
LIGHT = (200, 230, 245)   # BGR, бежеве


def render_board(grid=None, cell: int = 100) -> np.ndarray:
    """Вигляд зверху: білі знизу, a1 темне внизу ліворуч. Повертає (8*cell)x(8*cell) BGR."""
    size = 8 * cell
    img = np.zeros((size, size, 3), np.uint8)
    for r in range(8):
        for c in range(8):
            x1, y1 = c * cell, (7 - r) * cell
            color = DARK if is_dark(r, c) else LIGHT
            cv2.rectangle(img, (x1, y1), (x1 + cell, y1 + cell), color, -1)
            if grid is None:
                continue
            p = grid[r][c]
            if p == ".":
                continue
            center = (x1 + cell // 2, y1 + cell // 2)
            fill = (245, 245, 245) if p in (WHITE_MAN, WHITE_KING) else (20, 20, 20)
            cv2.circle(img, center, int(cell * 0.38), fill, -1)
            if p in (WHITE_KING, BLACK_KING):
                cv2.circle(img, center, int(cell * 0.18), (0, 0, 220), -1)
    return img


def simulate_camera(board_img: np.ndarray, out_size=(1280, 720), tilt: float = 0.18, rot90: int = 0):
    """Накласти перспективу на плоску дошку. Повертає (кадр, 4 кути поля TL,TR,BR,BL у кадрі).

    rot90 -- на скільки чвертей повернути зображення (імітація різних положень камери).
    """
    w, h = out_size
    s = board_img.shape[0]
    src = np.float32([[0, 0], [s, 0], [s, s], [0, s]])
    dst = np.float32(
        [
            [w * (0.25 + tilt / 2), h * 0.12],
            [w * (0.75 - tilt / 2), h * 0.12],
            [w * 0.82, h * 0.90],
            [w * 0.18, h * 0.90],
        ]
    )
    H = cv2.getPerspectiveTransform(src, dst)
    frame = cv2.warpPerspective(board_img, H, out_size, borderValue=(120, 140, 160))
    corners = dst.copy()
    cur_h = h
    for _ in range(rot90 % 4):
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        corners = np.array([[cur_h - y, x] for x, y in corners], dtype=np.float32)
        cur_h = frame.shape[0]
    return frame, corners
