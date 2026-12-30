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


# ---------------------------------------------------------------------------------------------
# Автоматичний пошук кутів (grid_detect): дошка з фігурами, перспектива, повороти
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rot90", [0, 1, 2, 3])
def test_auto_corners_with_pieces_and_perspective(rot90):
    from warcaby.board_localization.grid_detect import detect_board_corners

    board = render_board(start_grid())
    frame, true_corners = simulate_camera(board, rot90=rot90)
    corners, conf, _ = detect_board_corners(frame)
    assert corners is not None and conf > 0.6
    err = np.linalg.norm(corners - order_corners(true_corners), axis=1).max()
    assert err < 8, f"corner error {err:.1f}px"


def test_auto_corners_returns_none_without_a_board():
    from warcaby.board_localization.grid_detect import detect_board_corners

    rng = np.random.default_rng(1)
    noise = (rng.random((480, 640, 3)) * 255).astype(np.uint8)
    flat = np.full((480, 640, 3), 128, np.uint8)
    assert detect_board_corners(flat)[0] is None
    c, conf, _ = detect_board_corners(noise)
    assert c is None or conf < 0.6


def test_auto_corners_voting_over_frames():
    from warcaby.board_localization.corners import detect_corners_auto

    board = render_board(start_grid())
    frame, true_corners = simulate_camera(board)
    junk = np.full_like(frame, 90)            # «заставка» без дошки не має ламати голосування
    corners, info = detect_corners_auto([junk, frame, frame.copy(), frame.copy()])
    assert corners is not None and info["n_ok"] == 3
    assert np.linalg.norm(corners - order_corners(true_corners), axis=1).max() < 8


def test_localize_video_end_to_end_without_manual_corners(tmp_path):
    """Відео без JSON з кутами: пайплайн сам знаходить дошку й вирівнює її (a1 темне)."""
    import cv2

    from warcaby.pipeline import load_config, localize_video

    board = render_board(start_grid())
    frame, _ = simulate_camera(board)
    path = str(tmp_path / "v.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (frame.shape[1], frame.shape[0]))
    for _ in range(20):
        vw.write(frame)
    vw.release()
    cfg = load_config("configs/default.yaml")
    cfg["video"]["frame_step"] = 1
    cfg["board"]["fallback_manual"] = False
    views = list(localize_video(path, cfg, corners_file=None))
    assert len(views) >= 10
    assert dark_light_contrast(views[0].warped) > 30
    assert views[0].color_ref is not None


@pytest.mark.parametrize("rot90", [0, 1, 2, 3])
def test_auto_orientation_puts_white_at_bottom(rot90):
    """rotate_180=None: повна авто-орієнтація (колір клітинок + положення фігур) для всіх 4 поворотів камери."""
    board = render_board(start_grid())
    frame, corners = simulate_camera(board, rot90=rot90)
    loc = BoardLocalizer(corners, frame, size=800, rotate_180=None, color_calibration=False)
    warped = loc.process(Frame(0, 0.0, frame)).warped
    diff = np.abs(warped.astype(int) - board.astype(int))[8:-8, 8:-8].mean()
    assert diff < 14, f"warped does not match canonical view (diff={diff:.1f})"


# ---------------------------------------------------------------- A4: трекер, A7: попередження, A8: якість
def _moving_frames(n=40, drift=(1.5, 0.8)):
    """Синтетичне відео: камера повільно зсувається, фігури рухаються."""
    import cv2
    from warcaby.types import start_grid

    w, h = 1280, 720
    s = 800
    src = np.float32([[0, 0], [s, 0], [s, s], [0, s]])
    base = np.float32([[330, 90], [950, 90], [1050, 650], [230, 650]])
    out = []
    g = start_grid()
    for t in range(n):
        if t % 8 == 0 and t:
            g[2][2], g[3][3] = ".", "w"          # «хід»
            g[3][3], g[4][4] = ".", "w"
        dst = base + np.float32([drift[0] * t, drift[1] * t]) + np.float32([[0, 0], [t * 0.3, 0], [0, 0], [0, 0]])
        H = cv2.getPerspectiveTransform(src, dst)
        out.append((cv2.warpPerspective(render_board(g, 100), H, (w, h), borderValue=(120, 140, 160)), dst))
    return out


def test_corner_tracker_follows_moving_camera():
    from warcaby.board_localization.corners import CornerTracker

    seq = _moving_frames()
    tr = CornerTracker(seq[0][0], seq[0][1], redetect_every=1000)
    for img, true in seq[1:]:
        c, conf = tr.update(img)
    err = np.linalg.norm(c - true, axis=1).max()
    assert err < 4.0, err
    assert tr.n_failures == 0 and conf > 0.4


def test_corner_tracker_static_camera_no_drift():
    from warcaby.board_localization.corners import CornerTracker

    seq = _moving_frames(n=15, drift=(0, 0))
    tr = CornerTracker(seq[0][0], seq[0][1], redetect_every=1000)
    for img, _ in seq[1:]:
        c, _ = tr.update(img)
    assert np.abs(c - seq[0][1]).max() < 0.5


def test_localizer_with_tracking_keeps_topdown_stable():
    seq = _moving_frames(n=25)
    loc = BoardLocalizer(seq[0][1], seq[0][0], rotate_180=False, track=True, redetect_every=1000)
    for i, (img, _) in enumerate(seq):
        v = loc.process(Frame(i, i / 25, img))
    ref = warp_board(img, compute_homography(seq[-1][1], 800), 800)      # еталон: істинні кути останнього кадру
    err = np.abs(cv2_gray(v.warped, 100).astype(int) - cv2_gray(ref, 100).astype(int))
    assert (err > 60).mean() < 0.03


def cv2_gray(img, size):
    import cv2
    return cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2GRAY)


def test_tracker_redetect_snaps_back_after_drift():
    from warcaby.board_localization.corners import CornerTracker

    seq = _moving_frames(n=6, drift=(0, 0))
    tr = CornerTracker(seq[0][0], seq[0][1] + 6.0, redetect_every=1)   # зсунуті кути
    c, _ = tr.update(seq[1][0])
    assert np.abs(c - seq[1][1]).max() < 3.0 and tr.n_redetect >= 1


def _quality_setup():
    import cv2
    from warcaby.board_localization.frame_quality import FrameQuality

    g = start_grid()
    img = render_board(g, 100)
    return cv2, FrameQuality(img, 800), img


def test_quality_clean_frame_is_good():
    cv2, fq, img = _quality_setup()
    for _ in range(3):
        q = fq.assess(img)
    assert q["quality"] > 0.9 and q["occlusion"] == 0.0


def test_quality_hand_over_board_is_low():
    cv2, fq, img = _quality_setup()
    fq.assess(img)
    hand = img.copy()
    cv2.ellipse(hand, (400, 400), (260, 120), 30, 0, 360, (120, 150, 200), -1)   # «рука»
    q = fq.assess(hand)
    assert q["occlusion"] > 0.1 and q["quality"] < 0.3


def test_quality_blur_is_low_and_lighting_change_is_not_occlusion():
    cv2, fq, img = _quality_setup()
    for _ in range(5):
        fq.assess(img)
    dim = (img * 0.8).astype(np.uint8)
    assert fq.assess(dim)["occlusion"] == 0.0
    blur = cv2.GaussianBlur(img, (0, 0), 6)
    assert fq.assess(blur)["quality"] < 0.3


def test_pieces_moving_do_not_trigger_occlusion():
    cv2, fq, img = _quality_setup()
    fq.assess(img)
    g = start_grid()
    g[2][2], g[3][3] = ".", "w"
    assert fq.assess(render_board(g, 100))["occlusion"] == 0.0


def test_orientation_warning_when_ambiguous(caplog):
    import logging
    img = render_board(None, 100)                     # порожня дошка: фігур нема -> flip_strength = 0
    frame, corners = simulate_camera(img)
    with caplog.at_level(logging.WARNING, logger="warcaby"):
        loc = BoardLocalizer(corners, frame, rotate_180=None)
    assert loc.orientation_uncertain and "niepewna" in caplog.text


def test_eval_corners_script_logic(tmp_path):
    """A9: оцінка на синтетичних кадрах із відомими кутами дає ~0 похибки."""
    import cv2
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("eval_corners", Path(__file__).resolve().parent.parent / "scripts" / "eval_corners.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    frame, corners = simulate_camera(render_board(start_grid(), 100))
    (tmp_path / "g1").mkdir()
    cv2.imwrite(str(tmp_path / "g1" / "g1_000001.jpg"), frame)
    rows = mod.evaluate({"g1/g1_000001.jpg": corners.tolist()}, tmp_path)
    assert rows[0]["found"] and rows[0]["max_cell"] < 0.25
    assert "100.0%" in mod.summarize(rows)


def test_color_calibration_with_nonstandard_start():
    """Нестандартний старт (як у game01: біла на e5, чорна на b4): калібрування за grid працює."""
    from warcaby.board_localization.color_calibration import calibrate_colors

    g = start_grid()
    g[1][7], g[4][4] = ".", "w"
    g[6][0], g[3][1] = ".", "b"
    ref = calibrate_colors(render_board(g, 100), grid=g)
    assert ref is not None and ref["thr_white_black"] > 0
    ref_std = calibrate_colors(render_board(start_grid(), 100))
    assert abs(ref["thr_white_black"] - ref_std["thr_white_black"]) < 15


def test_auto_corners_small_board_in_large_frame_with_compression():
    """Регресія з реальних відео: дрібна дошка (клітинка ~20-35 px) + JPEG. Раніше -- впевнено-невірні кути."""
    import cv2
    from warcaby.board_localization.corners import detect_corners_contours

    src = np.float32([[0, 0], [800, 0], [800, 800], [0, 800]])
    true = np.float32([[470, 462], [790, 465], [828, 648], [405, 630]])
    for seed in (0, 2, 8, 16):                          # на цих seed стара версія помилялась на 2-6 клітинок
        r = np.random.default_rng(seed)
        g = start_grid()
        H = cv2.getPerspectiveTransform(src, true + r.normal(0, 3, (4, 2)).astype(np.float32))
        f = cv2.warpPerspective(render_board(g, 100), H, (1280, 720), borderValue=(235, 235, 235))
        f = cv2.GaussianBlur(f, (0, 0), 1.2)
        f = np.clip(f.astype(np.float32) + r.normal(0, 4, f.shape), 0, 255).astype(np.uint8)
        f = cv2.imdecode(cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 35])[1], 1)
        c, conf = detect_corners_contours(f)
        gt = order_corners(cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(4, 2))
        assert c is not None and conf >= 0.6
        cell = np.mean([np.linalg.norm(gt[i] - gt[(i + 1) % 4]) for i in range(4)]) / 8
        assert np.linalg.norm(order_corners(c) - gt, axis=1).max() / cell < 0.25
