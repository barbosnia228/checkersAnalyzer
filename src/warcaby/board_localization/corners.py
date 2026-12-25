"""Пошук кутів ігрового поля (Etap 1).

Кути = 4 зовнішні кути СІТКИ 8x8 (не зовнішньої рамки дошки), порядок TL, TR, BR, BL.

Рівні складності (робити по порядку, див. docs/TASKS_A.md, A4):
  1. manual  -- клік мишею / JSON з кутами. Працює завжди, дає базову лінію для порівняння.
  2. auto_chessboard -- cv2.findChessboardCornersSB на порожній/майже порожній дошці. Реалізовано.
  3. auto_contours   -- TODO(A): Canny + Hough / контури для дошки з фігурами.
  4. tracking        -- TODO(A): оновлення кутів між кадрами (оптичний потік / повторна детекція + згладжування).
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .homography import order_corners


# --- 1. Ручний вибір --------------------------------------------------------------------
def load_corners(path: str) -> np.ndarray:
    data = json.loads(Path(path).read_text())
    return order_corners(data["corners"])


def save_corners(path: str, corners) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"corners": np.asarray(corners).tolist()}, indent=2))


def pick_corners_manually(frame: np.ndarray, window: str = "Wybierz 4 rogi pola gry") -> np.ndarray:
    """Клікніть 4 кути СІТКИ в довільному порядку; Enter -- підтвердити, Backspace -- скасувати останню."""
    pts: list[tuple[int, int]] = []
    canvas = frame.copy()

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)
    while True:
        canvas = frame.copy()
        for p in pts:
            cv2.circle(canvas, p, 6, (0, 0, 255), -1)
        cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == 13 and len(pts) == 4:
            break
        if key == 8 and pts:
            pts.pop()
        if key == 27:
            cv2.destroyWindow(window)
            raise KeyboardInterrupt("Anulowano wybór rogów")
    cv2.destroyWindow(window)
    return order_corners(pts)


# --- 2. Автоматично: внутрішні кути шахової сітки ----------------------------------------
def detect_corners_chessboard(frame: np.ndarray) -> np.ndarray | None:
    """Шукає 7x7 внутрішніх кутів сітки і екстраполює до 4 зовнішніх кутів поля.

    Працює на порожній дошці або з малою кількістю фігур; на повній дошці зазвичай повертає None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ok, inner = cv2.findChessboardCornersSB(gray, (7, 7), flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        return None
    inner = inner.reshape(7, 7, 2)
    # сітка внутрішніх кутів у «дошкових» координатах (1..7) -> піксель
    obj = np.array([[j + 1, i + 1] for i in range(7) for j in range(7)], dtype=np.float32)
    H, _ = cv2.findHomography(obj, inner.reshape(-1, 2).astype(np.float32))
    outer = np.array([[0, 0], [8, 0], [8, 8], [0, 8]], dtype=np.float32).reshape(-1, 1, 2)
    return order_corners(cv2.perspectiveTransform(outer, H).reshape(4, 2))


# --- 3. TODO ----------------------------------------------------------------------------
def detect_corners_contours(frame: np.ndarray) -> np.ndarray | None:
    """TODO(A4): робастний пошук для дошки з фігурами та руками в кадрі.

    Підказки: прибрати рамку/стіл (вибирати чотирикутник з регулярною сіткою ліній), Hough lines +
    кластеризація на дві сім'ї паралельних ліній, обирати найбільший чотирикутник.
    Враховувати: у кадрі може бути ДРУГА дошка і годинники; шов складаної дошки.
    """
    raise NotImplementedError


class CornerTracker:
    """TODO(A4): тримає кути між кадрами, згладжує, ловить збої.

    Мінімум: розраховувати кути на першому кадрі (manual/auto), далі оновлювати розрідженим
    оптичним потоком (cv2.calcOpticalFlowPyrLK) і перевіряти, що гомографія не «поплила».
    Повертати confidence (0..1) -- наприклад, за відхиленням від початкової геометрії.
    """

    def __init__(self, first_frame: np.ndarray, corners: np.ndarray):
        self.corners = np.asarray(corners, dtype=np.float32)
        self.prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)

    def update(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        raise NotImplementedError
