"""Запис партії у PDN (Portable Draughts Notation) і зворотне читання простих PDN для тестів."""

from __future__ import annotations

import re

from ..types import Game, Move, square_rc

_MOVE_RE = re.compile(r"[a-h][1-8](?:[-:][a-h][1-8])+")


def game_to_pdn(game: Game) -> str:
    headers = {"Event": "?", "White": "?", "Black": "?", "Result": "*", **game.headers}
    lines = [f'[{k} "{v}"]' for k, v in headers.items()]
    parts = []
    for i, m in enumerate(game.moves):
        if i % 2 == 0:
            parts.append(f"{i // 2 + 1}.")
        parts.append(m.notation())
    lines += ["", " ".join(parts), headers["Result"]]
    return "\n".join(lines) + "\n"


def parse_pdn_moves(text: str) -> list[list[str]]:
    """Дуже проста розбірка: повертає список шляхів [['c3','d4'], ['f6','e5'], ...].
    Коментарі {...} і варіанти (...) ігноруються. Для складних PDN використовуйте бібліотеку."""
    text = re.sub(r"\{.*?\}|\(.*?\)|\[.*?\]", " ", text, flags=re.S)
    return [re.split(r"[-:]", tok) for tok in _MOVE_RE.findall(text)]


def path_is_capture(token: str) -> bool:
    return ":" in token


__all__ = ["game_to_pdn", "parse_pdn_moves", "path_is_capture", "Move", "square_rc"]
