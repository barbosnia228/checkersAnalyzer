"""ОПЦІЙНО: внутрішнє калібрування ВЛАСНОЇ камери. Для чужих відео не потрібне (див. docs/TASKS_A.md, A3).

  python scripts/calibrate_camera.py --images "data/calibration/*.jpg" --cols 9 --rows 6 --square-mm 25

Роздрукуйте шахову сітку (кількість ВНУТРІШНІХ кутів = cols x rows), зніміть 15-20 кадрів під різними кутами.
Збережіть результат у data/calibration/camera.npz і ЗАПИШІТЬ rms (помилка репроекції) для звіту.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from warcaby.board_localization.calibration import calibrate_from_images, save_calibration  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--cols", type=int, default=9)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--square-mm", type=float, default=25.0)
    ap.add_argument("--out", default="data/calibration/camera.npz")
    a = ap.parse_args()
    res = calibrate_from_images(a.images, (a.cols, a.rows), a.square_mm)
    save_calibration(a.out, res)
    print(f"OK: {res['images_used']} zdjęć, błąd RMS = {res['rms']:.3f} px, zapisano {a.out}")


if __name__ == "__main__":
    main()
