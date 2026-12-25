"""Головний пайплайн (відповідальний: A). Відео -> звіт.

    video --A--> BoardView --B--> BoardState --C--> Game (PDN) --D--> errors, style, report

Кожен етап можна запустити окремо (cli.py), тому модулі не блокують один одного.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import yaml

from .board_localization import BoardLocalizer
from .board_localization.calibration import load_calibration
from .board_localization.corners import load_corners, pick_corners_manually, save_corners
from .types import BoardView, Frame
from .video_io import iter_frames


def load_config(path: str = "configs/default.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def build_localizer(first_frame: Frame, cfg: dict, corners_file: str | None = None) -> BoardLocalizer:
    bcfg = cfg["board"]
    corners_file = corners_file or bcfg.get("corners_file")
    if corners_file and Path(corners_file).exists():
        corners = load_corners(corners_file)
    elif bcfg["corners_mode"] == "manual":
        corners = pick_corners_manually(first_frame.image)
        if corners_file:
            save_corners(corners_file, corners)
    else:
        from .board_localization.corners import detect_corners_chessboard

        corners = detect_corners_chessboard(first_frame.image)
        if corners is None:
            raise RuntimeError("Auto-detekcja rogów nie powiodła się -- użyj corners_mode: manual")
    K = dist = None
    calib = bcfg.get("calibration_file")
    if calib and Path(calib).exists():
        K, dist = load_calibration(calib)
    return BoardLocalizer(corners, first_frame.image, bcfg["warped_size"], bcfg.get("rotate_180", False), K, dist,
                          color_calibration=bcfg.get("color_calibration", True))


def localize_video(video: str, cfg: dict, corners_file: str | None = None):
    """Генератор BoardView (етап A). Використовується і у debug-режимі, і у повному пайплайні."""
    frames = iter_frames(video, step=cfg["video"]["frame_step"])
    first = next(frames)
    loc = build_localizer(first, cfg, corners_file)
    yield loc.process(first)
    for fr in frames:
        yield loc.process(fr)


def run_pipeline(video: str, cfg: dict, out_dir: str = "outputs", corners_file: str | None = None):
    """Повний пайплайн. Етапи B, C, D підключаються по мірі готовності модулів."""
    from .analysis.errors import classify_errors
    from .analysis.style import classify_level, extract_features
    from .analysis.visualization import render_report
    from .detection import ClassicDetector, YoloDetector
    from .game.move_detector import reconstruct_game
    from .game.pdn import game_to_pdn
    from .game.state_tracker import stable_states

    dcfg = cfg["detection"]
    detector = YoloDetector(dcfg["weights"], dcfg["conf_threshold"]) if dcfg["backend"] == "yolo" else ClassicDetector()

    states = (detector.detect(v) for v in localize_video(video, cfg, corners_file))
    stable = list(stable_states(states, cfg["game"]["stable_frames"], cfg["game"]["min_confidence"]))
    game = reconstruct_game(stable)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "game.pdn").write_text(game_to_pdn(game))

    errors = classify_errors(game, cfg["analysis"]["engine_depth"], cfg["analysis"]["opening_moves"])
    styles = {s: classify_level(extract_features(game, s, errors)) for s in ("white", "black")}
    return render_report(game, errors, styles, str(out))


def save_debug_contact_sheet(views: list[BoardView], path: str, cols: int = 4, thumb: int = 240) -> None:
    """Склеїти кілька warped-кадрів в одну картинку -- швидко оцінити очима, чи гомографія «не пливе»."""
    import numpy as np

    if not views:
        return
    tiles = [cv2.resize(v.warped, (thumb, thumb)) for v in views]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(path, np.vstack(rows))
