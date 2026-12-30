"""Головний клас модуля A: Frame -> BoardView."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from ..types import BoardView, Frame
from .calibration import undistort
from .color_calibration import calibrate_colors
from .corners import CornerTracker
from .frame_quality import FrameQuality
from .homography import compute_homography, order_corners, warp_board
from .orientation import estimate_rotation_by_colors, resolve_180_by_pieces


log = logging.getLogger("warcaby")
FLIP_WEAK = 0.3   # |середнє зміщення в рядах| нижче цього -- орієнтація за фігурами ненадійна


class BoardLocalizer:
    """Кадр -> BoardView. track=False: статична камера (кути один раз); track=True: CornerTracker для рухомої."""

    def __init__(
        self,
        corners,
        first_frame: np.ndarray,
        size: int = 800,
        rotate_180: bool | None = False,
        probe_frames: list | None = None,
        K: np.ndarray | None = None,
        dist: np.ndarray | None = None,
        color_calibration: bool = True,
        track: bool = False,
        redetect_every: int = 60,
        frame_quality: bool = True,
        start_grid: list | None = None,
    ):
        self.size = size
        self.K, self.dist = K, dist
        self.corners = order_corners(corners)
        ref = self._prepare(first_frame)
        k = estimate_rotation_by_colors(ref, self.corners, size)
        self.flip_strength = None
        if rotate_180 is None:       # авто: за положенням білих/чорних фігур (голосування по probe_frames)
            views = [warp_board(self._prepare(f), compute_homography(self.corners, size, rotation=k), size)
                     for f in (probe_frames or [first_frame])]
            rotate_180, self.flip_strength = resolve_180_by_pieces(views)
        self.orientation_uncertain = False
        if self.flip_strength is not None and self.flip_strength < FLIP_WEAK:
            self.orientation_uncertain = True
            log.warning("Orientacja planszy niepewna (flip_strength=%.2f < %.2f): sprawdź topdown/contact_sheet "
                        "i w razie potrzeby ustaw board.rotate_180 ręcznie (true/false).", self.flip_strength, FLIP_WEAK)
        if rotate_180:
            k += 2
        self.rotation = k % 4
        self.H = compute_homography(self.corners, size, rotation=self.rotation)
        # Кольорове калібрування за першим кадром (початкова позиція). None, якщо кадр на неї не схожий.
        self.color_ref = (
            calibrate_colors(warp_board(ref, self.H, size), grid=start_grid) if color_calibration else None
        )
        self.tracker = CornerTracker(ref, self.corners, redetect_every=redetect_every) if track else None
        self.quality = FrameQuality(warp_board(ref, self.H, size), size) if frame_quality else None

    def _prepare(self, img: np.ndarray) -> np.ndarray:
        if self.K is not None and self.dist is not None:
            return undistort(img, self.K, self.dist)
        return img

    def process(self, frame: Frame) -> BoardView:
        img = self._prepare(frame.image)
        corner_conf = 1.0
        if self.tracker is not None:
            self.corners, corner_conf = self.tracker.update(img)
            self.H = compute_homography(self.corners, self.size, rotation=self.rotation)
        warped = warp_board(img, self.H, self.size)
        if self.quality is not None:
            q = self.quality.assess(warped)
        else:
            sharp = float(cv2.Laplacian(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            q = {"sharpness": sharp, "occlusion": 0.0, "motion": 0.0, "quality": 1.0}
        return BoardView(
            frame_index=frame.index,
            timestamp_s=frame.timestamp_s,
            warped=warped,
            homography=self.H,
            corners=np.roll(self.corners, -self.rotation, axis=0),
            size=self.size,
            confidence=float(min(corner_conf, q["quality"])),
            sharpness=q["sharpness"],
            original=img,
            color_ref=self.color_ref,
            quality=q["quality"],
            occlusion=q["occlusion"],
            motion=q["motion"],
        )
