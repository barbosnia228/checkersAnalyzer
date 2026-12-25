"""Головний клас модуля A: Frame -> BoardView."""

from __future__ import annotations

import cv2
import numpy as np

from ..types import BoardView, Frame
from .calibration import undistort
from .color_calibration import calibrate_colors
from .homography import compute_homography, order_corners, warp_board
from .orientation import estimate_rotation_by_colors


class BoardLocalizer:
    """Статична камера: кути задаються один раз. Для рухомої камери -- підключити CornerTracker (TODO A4)."""

    def __init__(
        self,
        corners,
        first_frame: np.ndarray,
        size: int = 800,
        rotate_180: bool = False,
        K: np.ndarray | None = None,
        dist: np.ndarray | None = None,
        color_calibration: bool = True,
    ):
        self.size = size
        self.K, self.dist = K, dist
        self.corners = order_corners(corners)
        ref = self._prepare(first_frame)
        k = estimate_rotation_by_colors(ref, self.corners, size)
        if rotate_180:
            k += 2
        self.rotation = k % 4
        self.H = compute_homography(self.corners, size, rotation=self.rotation)
        # Кольорове калібрування за першим кадром (початкова позиція). None, якщо кадр на неї не схожий.
        self.color_ref = (
            calibrate_colors(warp_board(ref, self.H, size)) if color_calibration else None
        )

    def _prepare(self, img: np.ndarray) -> np.ndarray:
        if self.K is not None and self.dist is not None:
            return undistort(img, self.K, self.dist)
        return img

    def process(self, frame: Frame) -> BoardView:
        img = self._prepare(frame.image)
        warped = warp_board(img, self.H, self.size)
        sharp = float(cv2.Laplacian(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        return BoardView(
            frame_index=frame.index,
            timestamp_s=frame.timestamp_s,
            warped=warped,
            homography=self.H,
            corners=np.roll(self.corners, -self.rotation, axis=0),
            size=self.size,
            confidence=1.0,  # TODO(A4): рахувати з CornerTracker
            sharpness=sharp,
            original=img,
            color_ref=self.color_ref,
        )
