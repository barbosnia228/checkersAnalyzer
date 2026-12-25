"""Модуль D: Etap 5 -- Klasyfikacja błędów (4 типи з завдання викладача)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..types import Game, Move


class ErrorType(str, Enum):
    TACTICAL = "błąd taktyczny"          # natychmiastowa strata pionka
    MISSED_CAPTURE = "przeoczenie bicia"  # у російських шашках взяття обов'язкове -> тут = ВИБІР ГІРШОГО
                                          # варіанта взяття / втрата вигідного обміну (див. docs/RULES.md)
    KING_LOSS = "utrata damki"           # хід, що веде до втрати дамки
    BAD_OPENING = "zły debiut"           # відхід від відомих дебютів (потрібна база дебютів)


@dataclass
class MoveError:
    move_index: int
    side: str
    type: ErrorType
    loss: float        # на скільки хід гірший за найкращий (оцінка рушія)
    note: str = ""


def classify_errors(game: Game, depth: int = 6, opening_moves: int = 6) -> list[MoveError]:
    """TODO(D): пройти партію, для кожного ходу порівняти з рушієм і віднести помилку до типу."""
    raise NotImplementedError
