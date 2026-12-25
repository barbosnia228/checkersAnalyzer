"""Модуль C: правила РОСІЙСЬКИХ шашок (docs/RULES.md). Спільна залежність для C і D -- робити ПЕРШИМ.

Публічний інтерфейс (не змінювати сигнатури без обговорення -- D будує рушій поверх нього):

    legal_moves(grid, side)  -> list[Move]    # з урахуванням обов'язкового взяття
    apply_move(grid, move)   -> Grid          # нова позиція (grid не мутується)
    is_game_over(grid, side) -> str | None    # 'white' | 'black' (переможець) | None

Ключові пункти (див. RULES.md):
  * взяття обов'язкове; правила більшості немає (можна обрати будь-яку послідовність, але добити до кінця);
  * проста шашка б'є і вперед, і назад;
  * збиті шашки знімаються після завершення ходу, двічі через одну шашку не перестрибують;
  * шашка, що дійшла до останнього ряду під час взяття і може бити далі, продовжує як ДАМКА;
  * дамка літаюча (ходить і б'є на будь-яку відстань, приземляється на будь-яке вільне поле за збитою).
"""

from __future__ import annotations

from ..types import Grid, Move


def legal_moves(grid: Grid, side: str) -> list[Move]:
    raise NotImplementedError("TODO(C): ходи з обов'язковим взяттям, багаторазові взяття, літаюча дамка")


def apply_move(grid: Grid, move: Move) -> Grid:
    raise NotImplementedError("TODO(C)")


def is_game_over(grid: Grid, side_to_move: str) -> str | None:
    raise NotImplementedError("TODO(C)")
