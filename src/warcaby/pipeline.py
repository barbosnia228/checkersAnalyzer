"""Головний пайплайн (відповідальний: A). Відео -> звіт.

    video --A--> BoardView --B--> BoardState --C--> Game (PDN) --D--> errors, style, report

Кожен етап можна запустити окремо (cli.py), тому модулі не блокують один одного.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path

import cv2
import yaml

from .board_localization import BoardLocalizer
from .board_localization.calibration import load_calibration
from .board_localization.corners import detect_corners_auto, load_corners, pick_corners_manually, save_corners
from .types import BoardView, Frame
from .video_io import iter_frames


log = logging.getLogger("warcaby")


def load_config(path: str = "configs/default.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def find_corners(buffer: list[Frame], cfg: dict, corners_file: str | None):
    """Кути поля: 1) з JSON, якщо є; 2) автоматично (голосування по кадрах); 3) вручну, якщо авто не вдалося."""
    bcfg = cfg["board"]
    corners_file = corners_file or bcfg.get("corners_file")
    if corners_file and Path(corners_file).exists():
        return load_corners(corners_file)
    mode = bcfg.get("corners_mode", "auto")
    corners = None
    if mode == "auto":
        corners, info = detect_corners_auto([f.image for f in buffer])
        log.info("auto corners: %s", info)
        if corners is None:
            log.warning("Auto-detekcja rogów nie powiodła się (%s). Przechodzę do wyboru ręcznego.", info)
    if corners is None:
        if not bcfg.get("fallback_manual", True) and mode == "auto":
            raise RuntimeError("Auto-detekcja rogów nie powiodła się, a fallback_manual=false")
        corners = pick_corners_manually(buffer[0].image)
    if corners_file:
        save_corners(corners_file, corners)
    return corners


def build_localizer(first_frame: Frame, corners, cfg: dict, probe_frames: list | None = None) -> BoardLocalizer:
    bcfg = cfg["board"]
    r180 = bcfg.get("rotate_180", "auto")
    r180 = None if str(r180).lower() == "auto" else bool(r180)
    K = dist = None
    calib = bcfg.get("calibration_file")
    if calib and Path(calib).exists():
        K, dist = load_calibration(calib)
    fen = (cfg.get("game") or {}).get("start_fen")
    start = None
    if fen and str(fen).lower() != "standard":
        from .game.pdn import parse_fen
        start = parse_fen(fen)[0]
    return BoardLocalizer(corners, first_frame.image, size=bcfg["warped_size"], rotate_180=r180,
                          probe_frames=probe_frames, K=K, dist=dist,
                          color_calibration=bcfg.get("color_calibration", True),
                          track=bool(bcfg.get("tracking", False)),
                          redetect_every=int(bcfg.get("redetect_every", 60)),
                          frame_quality=bool(bcfg.get("frame_quality", True)), start_grid=start)


def localize_video(video: str, cfg: dict, corners_file: str | None = None):
    """Генератор BoardView (етап A). Використовується і у debug-режимі, і у повному пайплайні.

    Кути знаходяться автоматично по перших N кадрах (video.corner_probe_frames) після video.start_s.
    """
    vcfg = cfg["video"]
    frames = iter_frames(video, step=vcfg["frame_step"], start_s=vcfg.get("start_s", 0.0), end_s=vcfg.get("end_s"))
    buffer = list(itertools.islice(frames, vcfg.get("corner_probe_frames", 12)))
    if not buffer:
        raise RuntimeError("Wideo jest puste (lub zakres czasu poza wideo)")
    corners = find_corners(buffer, cfg, corners_file)
    loc = build_localizer(buffer[0], corners, cfg, probe_frames=[f.image for f in buffer])
    for fr in itertools.chain(buffer, frames):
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
    (out / "game.pdn").write_text(game_to_pdn(game), encoding="utf-8")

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
