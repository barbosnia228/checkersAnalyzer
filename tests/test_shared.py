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


# ------------------------------------------------------------------ A12: датасет
def test_split_by_game_no_leak_and_overrides():
    from warcaby.dataset import check_no_leak, split_games

    games = [f"g{i}" for i in range(10)]
    s = split_games(games, seed=1, overrides={"test": ["g3"]})
    check_no_leak(s)
    assert sorted(sum(s.values(), [])) == games and "g3" in s["test"] and s["val"] and s["test"]
    assert s == split_games(games, seed=1, overrides={"test": ["g3"]})      # детермінізм


def test_leak_detected():
    import pytest
    from warcaby.dataset import check_no_leak

    with pytest.raises(ValueError):
        check_no_leak({"train": ["a"], "val": ["a"], "test": []})


def test_validate_label_file(tmp_path):
    from warcaby.dataset import game_of, validate_label_file

    ok = tmp_path / "a.txt"
    ok.write_text("0 0.5 0.5 0.1 0.2\n3 0.1 0.1 0.05 0.05\n", encoding="utf-8")
    bad = tmp_path / "b.txt"
    bad.write_text("7 0.5 0.5 0.1 0.2\n0 1.5 0.5 0.1 0.2\n0 0.5\n", encoding="utf-8")
    assert validate_label_file(ok) == [] and len(validate_label_file(bad)) == 3
    assert game_of("my_game_01_000120.jpg") == "my_game_01"


def test_build_yolo_dataset(tmp_path):
    import cv2
    import numpy as np
    from warcaby.dataset import build_yolo_dataset

    fr, an = tmp_path / "frames", tmp_path / "ann"
    for g in ("g1", "g2", "g3"):
        (fr / g).mkdir(parents=True)
        (an / g).mkdir(parents=True)
        for k in range(2):
            cv2.imwrite(str(fr / g / f"{g}_{k:06d}.jpg"), np.zeros((20, 20, 3), np.uint8))
            (an / g / f"{g}_{k:06d}.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    split = {"train": ["g1"], "val": ["g2"], "test": ["g3"]}
    st = build_yolo_dataset(split, str(fr), str(an), str(tmp_path / "yolo"))
    assert st["train"]["frames"] == 2 and st["test"]["instances"][1] == 2
    assert (tmp_path / "yolo" / "dataset.yaml").exists()
    assert len(list((tmp_path / "yolo" / "val" / "labels").glob("*.txt"))) == 2


# ------------------------------------------------------------------ нестандартний старт: FEN у PDN
def test_parse_real_pdn_with_fen_and_multicapture():
    from pathlib import Path
    from warcaby.game.pdn import parse_pdn
    from warcaby.types import start_grid

    d = parse_pdn((Path(__file__).parent / "fixtures" / "game01_ref.pdn").read_text(encoding="utf-8"))
    assert d["headers"]["GameType"] == "25" and d["side_to_move"] == "white"
    g = d["start"]
    assert g != start_grid()
    assert g[4][4] == "w"                                              # e5 зайнята білою
    assert g[1][7] == "." and g[3][1] == "b" and g[6][0] == "."       # h2 порожнє, b4 чорна, a7 порожнє
    assert sum(r.count("w") for r in g) == 12 and sum(r.count("b") for r in g) == 12
    m = d["moves"]
    assert m[0] == ["a3", "c5", "a7"] and m[1] == ["d6", "f4", "h2"]   # подвійні взяття
    assert len(m) == 50 and m[-1] == ["e7", "d6"]


def test_fen_roundtrip_and_errors():
    import pytest
    from warcaby.game.pdn import grid_to_fen, parse_fen
    from warcaby.types import start_grid

    g, side = parse_fen(grid_to_fen(start_grid()))
    assert g == start_grid() and side == "white"
    g, _ = parse_fen("W:WKa1,b2:Bc7")
    assert g[0][0] == "W" and g[1][1] == "w" and g[6][2] == "b"
    with pytest.raises(ValueError):
        parse_fen("W:Wb1:Bc7")          # b1 -- світле поле
    with pytest.raises(ValueError):
        parse_fen("garbage")


def test_game_to_pdn_writes_fen_for_nonstandard_start():
    from warcaby.game.pdn import game_to_pdn, parse_pdn
    from warcaby.types import Game, start_grid

    g = start_grid()
    g[1][7] = "."
    g[4][4] = "w"
    text = game_to_pdn(Game(moves=[], start=g))
    assert 'SetUp "1"' in text and "FEN" in text and parse_pdn(text)["start"] == g
    assert "FEN" not in game_to_pdn(Game(moves=[]))
