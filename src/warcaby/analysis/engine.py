"""Модуль D: Etap 4 -- Analiza strategiczna (порівняння ходу гравця з найкращим ходом рушія).

Рушій будується поверх warcaby.game.rules (legal_moves/apply_move). Готової бібліотеки для
російських шашок у Python не гарантовано -- план: minimax + alpha-beta з простою оцінкою
(матеріал: шашка=1, дамка~2.5-3; бонус за просування; контроль центру).
"""

from __future__ import annotations

from ..types import Grid, Move


def evaluate(grid: Grid, side: str) -> float:
    """TODO(D): оцінка позиції з точки зору side (матеріал + позиційні бонуси)."""
    raise NotImplementedError


def best_move(grid: Grid, side: str, depth: int = 6) -> tuple[Move, float]:
    """TODO(D): alpha-beta. Повертає (найкращий хід, оцінка)."""
    raise NotImplementedError


def score_loss(grid: Grid, played: Move, side: str, depth: int = 6) -> float:
    """TODO(D): наскільки програє хід гравця порівняно з найкращим: eval(best) - eval(played)."""
    raise NotImplementedError
