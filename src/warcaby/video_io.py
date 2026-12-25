"""Читання відео (модуль A)."""

from __future__ import annotations

from typing import Iterator

import cv2

from .types import Frame


def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie można otworzyć wideo: {path}")
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 0.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def iter_frames(path: str, step: int = 1, start_s: float = 0.0, end_s: float | None = None) -> Iterator[Frame]:
    """Генератор кадрів. Кожен step-й кадр, у проміжку [start_s, end_s]."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Nie można otworzyć wideo: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    idx = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            t = idx / fps
            if t >= start_s and (end_s is None or t <= end_s) and idx % step == 0:
                yield Frame(index=idx, timestamp_s=t, image=img)
            idx += 1
            if end_s is not None and t > end_s:
                break
    finally:
        cap.release()
