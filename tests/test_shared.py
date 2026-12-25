"""Тести спільних контрактів (types), PDN і метрик."""

from warcaby.detection.metrics import per_class_prf
from warcaby.game.pdn import game_to_pdn, parse_pdn_moves
from warcaby.types import Game, Move, is_dark, square_name, square_rc, start_grid


def test_square_naming_roundtrip():
    assert square_name(0, 0) == "a1" and square_name(7, 7) == "h8" and square_name(2, 2) == "c3"
    for r in range(8):
        for c in range(8):
            assert square_rc(square_name(r, c)) == (r, c)


def test_a1_is_dark_h1_is_light():
    assert is_dark(0, 0) and not is_dark(0, 7)


def test_start_grid_12_vs_12_on_dark_squares():
    g = start_grid()
    flat = [p for row in g for p in row]
    assert flat.count("w") == 12 and flat.count("b") == 12
    assert all(is_dark(r, c) for r in range(8) for c in range(8) if g[r][c] != ".")


def test_move_notation():
    assert Move("white", ["c3", "d4"]).notation() == "c3-d4"
    assert Move("white", ["c3", "e5", "g7"], captured=["d4", "f6"]).notation() == "c3:e5:g7"


def test_pdn_roundtrip():
    g = Game(moves=[Move("white", ["c3", "d4"]), Move("black", ["f6", "e5"]), Move("white", ["d4", "f6"], captured=["e5"])])
    text = game_to_pdn(g)
    assert parse_pdn_moves(text) == [["c3", "d4"], ["f6", "e5"], ["d4", "f6"]]


def test_prf_perfect_and_imperfect():
    g = start_grid()
    perfect = per_class_prf([g], [g])
    assert perfect["accuracy"] == 1.0 and perfect["board_exact"] == 1.0
    wrong = [row[:] for row in g]
    wrong[0][0] = "."
    res = per_class_prf([g], [wrong])
    assert res["board_exact"] == 0.0 and res["w"]["recall"] < 1.0
