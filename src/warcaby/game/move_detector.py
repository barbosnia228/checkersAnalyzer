"""Модуль C: Etap 3 -- Rekonstrukcja partii; El. 6 -- Rozpoznawanie zdarzeń.

Вимоги з завдання: ruch zwykły, bicie, wielokrotne bicie, promocja na damkę.
"""

from __future__ import annotations

from ..types import BoardState, Game, Grid, Move


def detect_move(prev: Grid, curr: Grid, side: str) -> Move | None:
    """TODO(C): різниця двох СТАБІЛЬНИХ позицій -> один хід.

    1. diff: які поля стали порожніми, які заповнились, які змінили тип фігури (promocja).
    2. Кандидати = legal_moves(prev, side). Обрати той, чий apply_move дає curr.
    3. Якщо кандидатів кілька (однаковий початок/кінець/набір збитих, різний шлях) -> ambiguous=True.
    4. Якщо жодного -> None (помилка детекції; викликач відкочується до останнього легального стану).
    """
    raise NotImplementedError


def reconstruct_game(states: list[BoardState]) -> Game:
    """TODO(C): послідовність стабільних станів -> Game (ходи з часовими мітками!).

    Часові мітки Move.timestamp_s потрібні модулю D для «czas między ruchami» (Etap 6).
    Усе, що довелося виправляти/пропускати, записувати в Game.warnings.
    """
    raise NotImplementedError
