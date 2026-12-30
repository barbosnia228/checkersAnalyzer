"""Запис партії у PDN (Portable Draughts Notation) і зворотне читання простих PDN для тестів."""

from __future__ import annotations

import re

from ..types import Game, Move, empty_grid, is_dark, square_name, square_rc, start_grid

_MOVE_RE = re.compile(r"[a-h][1-8](?:[-:][a-h][1-8])+")


def parse_fen(fen: str) -> tuple[list, str]:
    """PDN/FEN 'W:Wa1,a3,Kb2:Bb8,c7' -> (grid 8x8, хто ходить 'white'|'black'). K перед полем = дамка."""
    parts = fen.strip().strip('"').split(":")
    if len(parts) != 3 or parts[0].upper() not in ("W", "B"):
        raise ValueError(f"Niepoprawny FEN: {fen!r}")
    grid = empty_grid()
    for part in parts[1:]:
        color = part[0].upper()
        if color not in ("W", "B"):
            raise ValueError(f"Niepoprawny FEN (kolor): {fen!r}")
        for tok in filter(None, (t.strip() for t in part[1:].split(","))):
            king = tok[0].upper() == "K"
            sq = tok[1:] if king else tok
            if not re.fullmatch(r"[a-h][1-8]", sq):
                raise ValueError(f"Niepoprawne pole w FEN: {tok!r}")
            r, c = square_rc(sq)
            if not is_dark(r, c):
                raise ValueError(f"Pole {sq} jest jasne -- pionki stoją tylko na ciemnych")
            if grid[r][c] != ".":
                raise ValueError(f"Pole {sq} zajęte dwa razy")
            grid[r][c] = ("W" if king else "w") if color == "W" else ("B" if king else "b")
    return grid, ("white" if parts[0].upper() == "W" else "black")


def grid_to_fen(grid, side: str = "white") -> str:
    """Zwraca FEN w formacie jak w naszych PDN: 'W:Wa1,a3,Kb2:Bb8,c7' (kolejność: rzędy rosnąco)."""
    def lst(men, king):
        out = []
        for r in range(8):
            for c in range(8):
                if grid[r][c] in (men, king):
                    out.append(("K" if grid[r][c] == king else "") + square_name(r, c))
        return ",".join(out)
    return f"{'W' if side == 'white' else 'B'}:W{lst('w', 'W')}:B{lst('b', 'B')}"


def parse_pdn(text: str) -> dict:
    """Повне читання PDN: {'headers', 'start' (grid), 'side_to_move', 'moves' (шляхи)}.
    Якщо є SetUp "1" і FEN -- стартова позиція з FEN (нестандартна), інакше стандартна. GameType 25 = російські шашки."""
    headers = dict(re.findall(r'\[(\w+)\s+"(.*?)"\]', text))
    start, side = start_grid(), "white"
    if headers.get("SetUp") == "1" and "FEN" in headers:
        start, side = parse_fen(headers["FEN"])
    return {"headers": headers, "start": start, "side_to_move": side, "moves": parse_pdn_moves(text)}


def game_to_pdn(game: Game) -> str:
    headers = {"Event": "?", "White": "?", "Black": "?", "Result": "*", **game.headers}
    if game.start != start_grid():                  # нестандартний старт -> SetUp + FEN
        headers.setdefault("SetUp", "1")
        headers.setdefault("FEN", grid_to_fen(game.start))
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


__all__ = ["game_to_pdn", "parse_pdn", "parse_pdn_moves", "parse_fen", "grid_to_fen", "path_is_capture", "Move", "square_rc"]
