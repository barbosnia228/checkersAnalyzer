"""Модуль B: Etap 2 -- Detekcja pionków; El. 4 (detekcja), El. 9 (uczenie maszynowe).

Вхід:  BoardView (вигляд зверху, 800x800) від модуля A.
Вихід: BoardState з grid 8x8 (символи '.', 'w', 'W', 'b', 'B') -- див. docs/INTERFACES.md.

Два підходи за завданням (реалізувати ОБИДВА, якщо вистачить часу -- це порівняння методів для звіту):
  * YOLO: класи white_man / white_king / black_man / black_king (4 класи)
  * класичний: колір + текстура + форма в кожній з 32 темних клітинок
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import BoardState, BoardView


class PieceDetector(ABC):
    @abstractmethod
    def detect(self, view: BoardView) -> BoardState:
        """BoardView -> BoardState. Не змінювати формат grid!"""


class YoloDetector(PieceDetector):
    """TODO(B): завантажити ваги (config detection.weights), прогнати view.warped,
    для кожного bbox взяти НИЖНЮ СЕРЕДИНУ (основу фігури), визначити поле через
    warcaby.board_localization.segmentation.warped_point_to_square.
    Дамка = стопка з двох шашок: окремий клас або евристика за висотою bbox.
    """

    def __init__(self, weights: str, conf_threshold: float = 0.4):
        self.weights = weights
        self.conf_threshold = conf_threshold

    def detect(self, view: BoardView) -> BoardState:
        raise NotImplementedError


class ClassicDetector(PieceDetector):
    """TODO(B): для кожної темної клітинки (cell_image з margin ~0.15) визначити:
    порожня / біла / чорна (колір) та шашка / дамка (кільця, розмір, друга фігура зверху).
    Підказки: HSV-порогування, HoughCircles, порівняння з «порожньою» еталонною клітинкою.
    """

    def detect(self, view: BoardView) -> BoardState:
        raise NotImplementedError
