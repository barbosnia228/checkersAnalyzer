"""Спільні контракти між модулями (A, B, C, D).

НЕ МІНЯТИ без обговорення всією командою: від цього файлу залежать усі модулі.
Повний опис: docs/INTERFACES.md

Система координат дошки
-----------------------
* grid[r][c]: r = 0 -> ряд 1 (сторона білих), r = 7 -> ряд 8.
              c = 0 -> вертикаль a,           c = 7 -> вертикаль h.
* a1 = grid[0][0] -- ТЕМНЕ поле (російські шашки). Темні поля: (r + c) % 2 == 0.
* Назва поля: "abcdefgh"[c] + str(r + 1)   (напр. grid[2][2] -> "c3").

Символи фігур
-------------
'.' порожнє поле | 'w' біла шашка | 'W' біла дамка | 'b' чорна шашка | 'B' чорна дамка
Світлі поля завжди '.'.

Вигляд «зверху» (warped image)
------------------------------
Квадрат size x size (за замовчуванням 800), білі знизу, a1 у лівому нижньому куті.
Піксель (x, y) -> c = x // cell, r = 7 - y // cell, де cell = size // 8.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

FILES = "abcdefgh"
EMPTY, WHITE_MAN, WHITE_KING, BLACK_MAN, BLACK_KING = ".", "w", "W", "b", "B"
PIECE_SYMBOLS = (EMPTY, WHITE_MAN, WHITE_KING, BLACK_MAN, BLACK_KING)

Grid = list  # list[list[str]], 8x8


def square_name(r: int, c: int) -> str:
    """(0, 0) -> 'a1', (2, 2) -> 'c3'."""
    return f"{FILES[c]}{r + 1}"


def square_rc(name: str) -> tuple[int, int]:
    """'c3' -> (2, 2)."""
    return int(name[1]) - 1, FILES.index(name[0])


def is_dark(r: int, c: int) -> bool:
    return (r + c) % 2 == 0


def empty_grid() -> Grid:
    return [[EMPTY] * 8 for _ in range(8)]


def start_grid() -> Grid:
    """Початкова позиція: 12 білих на рядах 1-3, 12 чорних на рядах 6-8."""
    g = empty_grid()
    for r in range(8):
        for c in range(8):
            if not is_dark(r, c):
                continue
            if r <= 2:
                g[r][c] = WHITE_MAN
            elif r >= 5:
                g[r][c] = BLACK_MAN
    return g


# ----------------------------------------------------------------------------
# Модуль A  ->  решта
# ----------------------------------------------------------------------------
@dataclass
class Frame:
    index: int            # номер кадру у відео
    timestamp_s: float    # час від початку відео, секунди
    image: np.ndarray     # BGR (як читає OpenCV)


@dataclass
class BoardView:
    """Результат локалізації дошки для одного кадру (вихід модуля A)."""
    frame_index: int
    timestamp_s: float
    warped: np.ndarray                 # size x size, вигляд зверху, білі знизу
    homography: np.ndarray             # 3x3: піксель оригінального кадру -> піксель warped
    corners: np.ndarray                # 4x2, кути ігрового поля в оригіналі (TL,TR,BR,BL після орієнтації)
    size: int = 800
    confidence: float = 1.0            # 0..1, якість локалізації (A визначає)
    sharpness: float = 0.0             # дисперсія Лапласіана warped (низька = розмиття руху)
    original: Optional[np.ndarray] = None   # кадр (після undistort, якщо є) -- ТОЙ САМИЙ, до якого застосовна homography.
                                             # Для косої камери B детектує саме на ньому, а не на warped (див. INTERFACES.md)
    color_ref: Optional[dict] = None   # кольорова калібровка відео (white_piece, black_piece, ... + пороги), якщо є
    quality: float = 1.0               # 0..1, придатність кадру (різкість + немає руки над дошкою); див. frame_quality.py
    occlusion: float = 0.0             # частка світлих клітинок з чужим об'єктом (рука), 0..1
    motion: float = 0.0                # середня різниця з попереднім кадром (великий => щось рухається)


# ----------------------------------------------------------------------------
# Модуль B  ->  C
# ----------------------------------------------------------------------------
@dataclass
class Detection:
    label: str                         # 'w' | 'W' | 'b' | 'B' (+ допоміжні, якщо потрібно)
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 у пікселях warped
    confidence: float


@dataclass
class BoardState:
    """Стан дошки в одному кадрі (вихід модуля B)."""
    frame_index: int
    timestamp_s: float
    grid: Grid                         # 8x8, див. символи вище
    confidence: float = 1.0            # мінімальна/середня впевненість по полях
    square_conf: Optional[list] = None # 8x8 впевненостей, якщо є


# ----------------------------------------------------------------------------
# Модуль C  ->  D
# ----------------------------------------------------------------------------
@dataclass
class Move:
    side: str                          # 'white' | 'black'
    path: list[str]                    # ['c3', 'd4'] або ['c3', 'e5', 'g7'] для багаторазового взяття
    captured: list[str] = field(default_factory=list)  # поля знятих шашок
    promoted: bool = False
    timestamp_s: float = 0.0           # коли хід завершено (за відео)
    frame_index: int = 0
    ambiguous: bool = False            # шлях відновлено неоднозначно

    @property
    def is_capture(self) -> bool:
        return bool(self.captured)

    def notation(self) -> str:
        """c3-d4  або  c3:e5:g7  (двокрапка = взяття)."""
        sep = ":" if self.is_capture else "-"
        return sep.join(self.path)


@dataclass
class Game:
    moves: list[Move]
    start: Grid = field(default_factory=start_grid)
    headers: dict = field(default_factory=dict)   # Event, White, Black, Date, Result...
    warnings: list[str] = field(default_factory=list)  # пропущені/виправлені помилки детекції
