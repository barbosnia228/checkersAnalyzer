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
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return order_corners(data["corners"])


def save_corners(path: str, corners) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"corners": np.asarray(corners).tolist()}, indent=2), encoding="utf-8")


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


# --- 3. Автоматично: решітка X-перехресть + RANSAC (grid_detect.py) ---------------------
def detect_corners_contours(frame: np.ndarray):
    """Автопошук кутів на кадрі з фігурами, руками, другою дошкою. Повертає (corners | None, confidence).

    Назва історична; реалізація -- grid_detect.detect_board_corners (сідлові точки + RANSAC по решітці).
    """
    from .grid_detect import detect_board_corners

    corners, conf, _ = detect_board_corners(frame)
    return corners, conf


def detect_corners_auto(frames: list[np.ndarray], min_conf: float = 0.6, max_spread: float = 0.03):
    """Голосування по кількох кадрах: медіана кутів із впевнених детекцій.

    max_spread -- допустимий розкид кутів між кадрами як частка ширини кадру (для нерухомої камери ~ <1 %).
    Повертає (corners | None, info). info = {"n_frames", "n_ok", "conf", "spread_px"}.
    """
    found = []
    for fr in frames:
        c, conf = detect_corners_contours(fr)
        if c is not None and conf >= min_conf:
            found.append((conf, c))
    info = {"n_frames": len(frames), "n_ok": len(found), "conf": 0.0, "spread_px": None}
    if not found:
        return None, info
    arr = np.stack([c for _, c in found])
    med = np.median(arr, axis=0)
    spread = float(np.max(np.linalg.norm(arr - med, axis=2)))
    info.update(conf=float(np.mean([f[0] for f in found])), spread_px=spread)
    if len(found) >= 3 and spread > max_spread * frames[0].shape[1]:
        # камера рухається або детекції нестабільні -- медіана недостовірна
        best = max(found, key=lambda t: t[0])[1]
        info["note"] = "unstable_detections_used_best_frame"
        return order_corners(best), info
    return order_corners(med), info


class CornerTracker:
    """Тримає кути дошки між кадрами для рухомої камери (A4).

    Алгоритм (формули для звіту -- у docs/TASKS_A.md):
      1. Ознаки (кути клітинок) беруться всередині квадрата дошки (маска) -- goodFeaturesToTrack.
      2. Піраміда Лукаса-Канаде дає зміщення; ознаки з великою помилкою прямо-назад (FB-error) відкидаються.
      3. Між кадрами t-1 -> t оцінюється гомографія кроку H_t (RANSAC); вона відсікає фігури, що рухаються
         (їхні точки -- outliers), і руку гравця.
      4. Кути оновлюються: c_t = H_t(c_{t-1}). Впевненість = частка inliers.
      5. Якщо камера нерухома (макс. зміщення кутів < dead_band px) -- кути лишаються незмінними (нема дрейфу).
      6. Дрейф накопичується, тому кожні redetect_every кадрів (і коли впевненість низька) кути
         перевизначаються автоматично (grid_detect) і приймаються, якщо близькі до відстежених
         (не далі max_snap_frac * діагональ дошки).
    """

    def __init__(self, first_frame: np.ndarray, corners: np.ndarray, redetect_every: int = 60,
                 dead_band: float = 0.4, min_inliers: int = 10, max_snap_frac: float = 0.08,
                 max_features: int = 300):
        self.corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        self.prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        self.redetect_every = redetect_every
        self.dead_band = dead_band
        self.min_inliers = min_inliers
        self.max_snap_frac = max_snap_frac
        self.max_features = max_features
        self.n_frames = 0
        self.n_failures = 0       # скільки кадрів трекінг не зміг оновити кути
        self.n_redetect = 0       # скільки разів кути були виправлені повторним автопошуком
        self.last_confidence = 1.0
        self._since_redetect = 0

    def _mask(self, shape) -> np.ndarray:
        m = np.zeros(shape[:2], np.uint8)
        cv2.fillConvexPoly(m, self.corners.astype(np.int32), 255)
        k = max(3, int(0.01 * max(shape[:2])))
        return cv2.erode(m, np.ones((k, k), np.uint8))

    def _step(self, gray: np.ndarray) -> tuple[np.ndarray | None, float]:
        pts = cv2.goodFeaturesToTrack(self.prev_gray, self.max_features, 0.01, 7, mask=self._mask(gray.shape))
        if pts is None or len(pts) < self.min_inliers:
            return None, 0.0
        lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, nxt, None, **lk)
        fb = np.linalg.norm((pts - back).reshape(-1, 2), axis=1)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        if ok.sum() < self.min_inliers:
            return None, 0.0
        a, b = pts.reshape(-1, 2)[ok], nxt.reshape(-1, 2)[ok]
        H, inl = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
        if H is None or inl is None or int(inl.sum()) < self.min_inliers:
            return None, 0.0
        new = cv2.perspectiveTransform(self.corners.reshape(-1, 1, 2), H).reshape(4, 2)
        return new.astype(np.float32), float(inl.sum()) / len(a)

    def update(self, frame: np.ndarray) -> tuple[np.ndarray, float]:
        """Новий кадр -> (кути TL,TR,BR,BL, впевненість 0..1)."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.n_frames += 1
        self._since_redetect += 1
        new, conf = self._step(gray)
        if new is None:
            self.n_failures += 1
            conf = 0.0
        elif np.abs(new - self.corners).max() >= self.dead_band:
            self.corners = new                      # нижче dead_band -- вважаємо камеру нерухомою
        if conf < 0.5 or self._since_redetect >= self.redetect_every:
            if self._try_redetect(frame) and conf == 0.0:
                conf = 0.5                          # відновлено автопошуком
        self.prev_gray = gray
        self.last_confidence = conf
        return self.corners.copy(), conf

    def _try_redetect(self, frame: np.ndarray) -> bool:
        self._since_redetect = 0
        from .grid_detect import detect_board_corners

        found, c, _ = detect_board_corners(frame)
        if found is None or c < 0.6:
            return False
        found = order_corners(found).astype(np.float32)
        diag = float(np.linalg.norm(self.corners[0] - self.corners[2]))
        if np.linalg.norm(found - self.corners, axis=1).max() <= self.max_snap_frac * diag:
            self.corners = found
            self.n_redetect += 1
            return True
        return False
