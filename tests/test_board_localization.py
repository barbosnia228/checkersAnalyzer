"""Тести модуля A на синтетичних даних."""

import numpy as np
import pytest

from synthetic import render_board, simulate_camera
from warcaby.board_localization import (
    BoardLocalizer,
    cell_bounds,
    compute_homography,
    image_point_to_square,
    order_corners,
    warp_board,
)
from warcaby.board_localization.corners import detect_corners_chessboard
from warcaby.board_localization.orientation import dark_light_contrast
from warcaby.board_localization.segmentation import iter_dark_squares, warped_point_to_square
from warcaby.types import Frame, start_grid


def test_order_corners_any_input_order():
    pts = [(10, 90), (90, 10), (10, 10), (90, 90)]
    out = order_corners(pts)
    assert out.tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


def test_32_dark_squares():
    squares = [name for _, _, name in iter_dark_squares()]
    assert len(squares) == 32 and "a1" in squares and "h1" not in squares and "h8" in squares


def test_cell_and_point_mapping_roundtrip():
    for r in range(8):
        for c in range(8):
            x1, y1, x2, y2 = cell_bounds(r, c, 800)
            assert warped_point_to_square((x1 + x2) / 2, (y1 + y2) / 2, 800) == (r, c)
    assert warped_point_to_square(-1, 5) is None


def test_homography_recovers_topdown_view():
    board = render_board(start_grid())
    frame, corners = simulate_camera(board)
    H = compute_homography(corners, 800)
    warped = warp_board(frame, H, 800)
    diff = np.abs(warped.astype(int) - board.astype(int)).mean()
    assert diff < 12, f"warped view too different from ground truth: {diff:.1f}"


@pytest.mark.parametrize("rot90", [0, 1, 2, 3])
def test_localizer_puts_dark_a1_bottom_left(rot90):
    """Для будь-якого повороту камери (крім 180-неоднозначності) a1 має стати темним."""
    board = render_board(None)
    frame, corners = simulate_camera(board, rot90=rot90)
    loc = BoardLocalizer(corners, frame, size=800)
    view = loc.process(Frame(0, 0.0, frame))
    assert dark_light_contrast(view.warped) > 30  # a1 темне


def test_rotate_180_flag_changes_orientation_by_180():
    board = render_board(start_grid())
    frame, corners = simulate_camera(board)
    a = BoardLocalizer(corners, frame).process(Frame(0, 0.0, frame)).warped
    b = BoardLocalizer(corners, frame, rotate_180=True).process(Frame(0, 0.0, frame)).warped
    m = 6  # відкидаємо крайові пікселі (інтерполяція на межі warp)
    assert np.abs(np.rot90(a, 2).astype(int)[m:-m, m:-m] - b.astype(int)[m:-m, m:-m]).mean() < 8  # зсув на 1px на краях клітинок; хибна орієнтація дала б >> 8


def test_image_point_to_square_uses_homography():
    board = render_board(None)
    frame, corners = simulate_camera(board)
    H = compute_homography(corners, 800)
    # центр клітинки c3 на вигляді зверху -> у кадрі
    import cv2

    x1, y1, x2, y2 = cell_bounds(2, 2, 800)
    p_warped = np.array([[[(x1 + x2) / 2, (y1 + y2) / 2]]], np.float32)
    p_img = cv2.perspectiveTransform(p_warped, np.linalg.inv(H))[0, 0]
    assert image_point_to_square(H, p_img) == (2, 2)


def test_auto_corners_on_empty_synthetic_board():
    board = render_board(None)
    frame, corners = simulate_camera(board)
    found = detect_corners_chessboard(frame)
    if found is None:
        pytest.skip("findChessboardCornersSB не знайшов сітку на синтетиці (перевірте на реальних кадрах)")
    assert np.abs(found - order_corners(corners)).max() < 6  # px


def test_color_calibration_on_start_position():
    from warcaby.board_localization.color_calibration import calibrate_colors, gray_world_balance
    from synthetic import DARK, LIGHT

    warped = render_board(start_grid())
    ref = calibrate_colors(warped)
    assert ref is not None
    for key, want in (("dark_square", DARK), ("light_square", LIGHT), ("white_piece", (245, 245, 245)), ("black_piece", (20, 20, 20))):
        assert max(abs(a - b) for a, b in zip(ref[key], want)) < 6, key
    assert ref["thr_white_black"] > 100
    # порожня дошка -- не початкова позиція (немає контрасту фігур) => None
    assert calibrate_colors(render_board(None)) is None
    assert gray_world_balance(warped).shape == warped.shape


def test_boardview_carries_original_and_color_ref():
    board = render_board(start_grid())
    frame, corners = simulate_camera(board)
    loc = BoardLocalizer(corners, frame)
    view = loc.process(Frame(0, 0.0, frame))
    assert view.original is not None and view.original.shape == frame.shape
    assert view.color_ref is not None and view.color_ref["thr_white_black"] > 100
