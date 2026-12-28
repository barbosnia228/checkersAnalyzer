"""Якість кадру для модуля C (A8): різкість, сторонні об'єкти над дошкою (рука), рух.

Ідея: на російських шашках фігури стоять ЛИШЕ на темних полях, тому світлі поля завжди порожні.
Якщо в центрі світлої клітинки колір відрізняється від еталона -- там щось чуже (рука, рукав, тінь).
Формули (для звіту):
    s_rel   = Lap_var(t) / median(Lap_var за останні N кадрів)                  (відносна різкість)
    occl    = |{світлі клітинки: частка пікселів з |I - g*I_ref| > thr перевищує p}| / 32
    motion  = mean |G_t - G_{t-1}|  (зменшені 100x100, розмиті)
    q       = clip((s_rel - 0.3)/0.4, 0, 1) * clip(1 - occl/0.1, 0, 1)
g -- глобальний коефіцієнт освітлення (медіана відношень по світлих клітинках).
Евристика: високі фігури у косій камері можуть «залазити» на сусідні світлі клітинки; еталон береться
з початкової позиції (там та сама картина), тому поріг occl навмисно грубий.
"""

from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from ..types import is_dark


class FrameQuality:
    def __init__(self, ref_warped: np.ndarray, size: int = 800, pixel_thr: float = 40.0,
                 cell_frac: float = 0.35, history: int = 30, ema: float = 0.05):
        self.size = size
        self.cell = size // 8
        self.pixel_thr = pixel_thr
        self.cell_frac = cell_frac
        self.ema = ema
        self._sharp_hist: deque[float] = deque(maxlen=history)
        self._prev_small: np.ndarray | None = None
        self.light = [(r, c) for r in range(8) for c in range(8) if not is_dark(r, c)]
        self.base = self._cell_medians(self._gray(ref_warped))

    @staticmethod
    def _gray(warped: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    def _patch(self, gray: np.ndarray, r: int, c: int) -> np.ndarray:
        m = int(self.cell * 0.25)
        x, y = c * self.cell, (7 - r) * self.cell
        return gray[y + m : y + self.cell - m, x + m : x + self.cell - m]

    def _cell_medians(self, gray: np.ndarray) -> np.ndarray:
        return np.array([np.median(self._patch(gray, r, c)) for r, c in self.light], np.float32)

    def assess(self, warped: np.ndarray) -> dict:
        gray = self._gray(warped)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        self._sharp_hist.append(sharp)
        s_rel = sharp / (float(np.median(self._sharp_hist)) + 1e-6)

        cur = self._cell_medians(gray)
        g = float(np.median(cur / np.maximum(self.base, 1.0)))     # глобальна зміна освітлення
        foreign = 0
        for (r, c), b in zip(self.light, self.base):
            p = self._patch(gray, r, c).astype(np.float32)
            if np.mean(np.abs(p - g * b) > self.pixel_thr) > self.cell_frac:
                foreign += 1
        occl = foreign / len(self.light)
        if occl == 0.0:                                            # еталон слідує за повільним дрейфом світла
            self.base = (1 - self.ema) * self.base + self.ema * cur / max(g, 1e-3)

        small = cv2.resize(gray, (100, 100), interpolation=cv2.INTER_AREA).astype(np.float32)
        motion = 0.0 if self._prev_small is None else float(np.mean(np.abs(small - self._prev_small)))
        self._prev_small = small

        q = float(np.clip((s_rel - 0.3) / 0.4, 0, 1) * np.clip(1 - occl / 0.1, 0, 1))
        return {"sharpness": sharp, "sharp_rel": s_rel, "occlusion": occl, "motion": motion, "quality": q}
