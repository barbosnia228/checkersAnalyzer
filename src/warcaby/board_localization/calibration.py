"""ОПЦІЙНО: внутрішнє калібрування камери (матриця камери, дисторсія) по знімках шахівниці.

Потрібне лише для ВЛАСНОЇ камери. Для відео з інтернету камера невідома, тож тут не застосовується;
пункт «Kalibracja kamery» у нашому проєкті тлумачиться інакше (див. docs/REPORT_OUTLINE.md, color_calibration.py).

Використання (скрипт): python scripts/calibrate_camera.py --images "data/calibration/*.jpg"
Для звіту: записати середню помилку репроекції (px), роздільність, кількість зображень.
"""

from __future__ import annotations

import glob

import cv2
import numpy as np


def calibrate_from_images(pattern: str, board_size=(9, 6), square_mm: float = 25.0):
    """board_size -- кількість ВНУТРІШНІХ кутів (колонки, рядки) калібрувальної дошки."""
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2) * square_mm
    obj_pts, img_pts, img_size, used = [], [], None, 0
    for path in sorted(glob.glob(pattern)):
        img = cv2.imread(path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, board_size)
        if not ok:
            continue
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        )
        obj_pts.append(objp)
        img_pts.append(corners)
        used += 1
    if used < 8:
        raise RuntimeError(f"Za mało poprawnych zdjęć kalibracyjnych: {used} (potrzeba >= 8, najlepiej 15-20)")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, img_size, None, None)
    return {"K": K, "dist": dist, "rms": float(rms), "images_used": used, "image_size": img_size}


def save_calibration(path: str, result: dict) -> None:
    np.savez(path, K=result["K"], dist=result["dist"], rms=result["rms"], image_size=result["image_size"])


def load_calibration(path: str) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    return d["K"], d["dist"]


def undistort(frame: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    return cv2.undistort(frame, K, dist)
