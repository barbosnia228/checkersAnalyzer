"""Гомографія: кути ігрового поля -> вигляд «зверху» (Etap 1, El. 2)."""

from __future__ import annotations

import cv2
import numpy as np


def order_corners(pts) -> np.ndarray:
    """Упорядкувати 4 точки: TL, TR, BR, BL (у системі координат зображення)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()  # y - x
    tl, br = pts[np.argmin(s)], pts[np.argmax(s)]
    tr, bl = pts[np.argmin(d)], pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def compute_homography(corners, size: int = 800, rotation: int = 0) -> np.ndarray:
    """H: піксель кадру -> піксель вигляду зверху.

    corners  -- 4 кути ІГРОВОГО ПОЛЯ (сітка 8x8, не зовнішня рамка дошки), порядок TL,TR,BR,BL.
    rotation -- 0..3: циклічний зсув кутів = поворот результату на rotation*90 градусів.
                Використовується модулем orientation, щоб a1 опинилось у лівому нижньому куті.
    """
    src = np.roll(np.asarray(corners, dtype=np.float32).reshape(4, 2), -rotation, axis=0)
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src, dst)


def warp_board(frame: np.ndarray, H: np.ndarray, size: int = 800) -> np.ndarray:
    return cv2.warpPerspective(frame, H, (size, size))


def project_points(H: np.ndarray, pts) -> np.ndarray:
    """Проєкція Nx2 точок гомографією H (піксель кадру -> warped)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)
