"""CLI:  python -m warcaby.cli <команда> ...

  corners   відео або картинка -> автоматично знайти кути дошки, зберегти JSON і картинку для перевірки очима
  localize  відео -> warped-кадри (debug для модуля A; працює вже зараз)
  run       повний пайплайн відео -> PDN -> звіт (працює, коли готові B, C, D)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import cv2

from .pipeline import load_config, localize_video, run_pipeline, save_debug_contact_sheet


def draw_grid_overlay(view):
    """Сітка 8x8 + підписи a1..h8 поверх ОРИГІНАЛЬНОГО кадру (рисунок для звіту й перевірка очима)."""
    import numpy as np

    img = view.original.copy()
    Hinv = np.linalg.inv(view.homography)
    cell = view.size / 8

    def proj(x, y):
        p = Hinv @ np.array([x, y, 1.0])
        return int(p[0] / p[2]), int(p[1] / p[2])

    for k in range(9):
        cv2.line(img, proj(k * cell, 0), proj(k * cell, view.size), (0, 255, 0), 2)
        cv2.line(img, proj(0, k * cell), proj(view.size, k * cell), (0, 255, 0), 2)
    for name_r in range(8):
        for c in range(8):
            if (name_r + c) % 2 == 0:
                x, y = proj((c + 0.15) * cell, (7 - name_r + 0.85) * cell)
                cv2.putText(img, "abcdefgh"[c] + str(name_r + 1), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return img


def print_localize_summary(views) -> None:
    """Підсумок для A: чи можна довіряти результату (замість дивитись на всі кадри)."""
    import numpy as np

    if not views:
        print("Brak klatek.")
        return
    q = np.array([v.quality for v in views])
    occ = np.array([v.occlusion for v in views])
    v0 = views[0]
    print(f"klatek: {len(views)} | jakość średnia {q.mean():.2f}, klatek z jakością <0.5: {(q < 0.5).sum()} "
          f"| zasłonięć (occlusion>0.1): {(occ > 0.1).sum()}")
    print(f"ostrość mediana {np.median([v.sharpness for v in views]):.0f}")
    print("kalibracja kolorów:", "OK" if v0.color_ref else "brak (pierwsza klatka to nie pozycja startowa)")
    print("sprawdź wzrokiem: grid_overlay.png (siatka na oryginale), contact_sheet.png (biali na dole, a1 ciemne po lewej); quality.csv -- jakość klatka po klatce")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):          # Windows (cp1251): польські літери в виводі
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="warcaby")
    ap.add_argument("--config", default="configs/default.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    cor = sub.add_parser("corners", help="автопошук кутів дошки + картинка для перевірки")
    cor.add_argument("source", help="відео або зображення")
    cor.add_argument("--out", default="outputs/corners")
    cor.add_argument("--json", default=None, help="куди зберегти кути (за замовчуванням <out>/corners.json)")
    cor.add_argument("--start", type=float, default=None, help="з якої секунди відео")
    cor.add_argument("--end", type=float, default=None)

    loc = sub.add_parser("localize", help="debug: зберегти warped-кадри")
    loc.add_argument("video")
    loc.add_argument("--out", default="outputs/localize")
    loc.add_argument("--corners", default=None, help="JSON з кутами (створиться, якщо вибирати мишею)")
    loc.add_argument("--max", type=int, default=40, help="макс. кількість кадрів")
    loc.add_argument("--track", action="store_true", help="рухома камера: трекінг кутів")
    for sp in (loc,):
        sp.add_argument("--start", type=float, default=None, help="з якої секунди відео (пропустити заставку)")
        sp.add_argument("--end", type=float, default=None, help="до якої секунди")

    run = sub.add_parser("run", help="повний пайплайн")
    run.add_argument("video")
    run.add_argument("--out", default="outputs")
    run.add_argument("--corners", default=None)
    run.add_argument("--start", type=float, default=None)
    run.add_argument("--end", type=float, default=None)

    args = ap.parse_args()
    cfg = load_config(args.config)
    if getattr(args, "start", None) is not None:
        cfg["video"]["start_s"] = args.start
    if getattr(args, "end", None) is not None:
        cfg["video"]["end_s"] = args.end
    if getattr(args, "track", False):
        cfg["board"]["tracking"] = True
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.cmd == "corners":
        import numpy as np

        from .board_localization.corners import detect_corners_auto, save_corners
        from .board_localization.homography import compute_homography, warp_board
        from .video_io import iter_frames

        img = cv2.imread(args.source)
        if img is not None:
            frames = [img]
        else:
            vcfg = cfg["video"]
            fr = iter_frames(args.source, step=max(1, vcfg["frame_step"]), start_s=vcfg.get("start_s", 0.0), end_s=vcfg.get("end_s"))
            frames = [f.image for f in list(__import__("itertools").islice(fr, vcfg.get("corner_probe_frames", 12)))]
        corners, info = detect_corners_auto(frames)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        if corners is None:
            print(f"NIE ZNALEZIONO planszy ({info}). Spróbuj: --start <sekunda z widoczną planszą> albo ręczny wybór rogów.")
            raise SystemExit(1)
        jpath = args.json or str(out / "corners.json")
        save_corners(jpath, corners)
        vis = frames[0].copy()
        cv2.polylines(vis, [corners.astype(np.int32)], True, (0, 0, 255), 3)
        for k, p in enumerate(corners):
            cv2.putText(vis, "TL TR BR BL".split()[k], (int(p[0]) + 8, int(p[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imwrite(str(out / "corners_overlay.png"), vis)
        cv2.imwrite(str(out / "topdown_preview.png"), warp_board(frames[0], compute_homography(corners, 800), 800))
        print(f"OK: {info}\nrogi -> {jpath}\nsprawdź wzrokiem: {out / 'corners_overlay.png'} oraz topdown_preview.png")
        return

    if args.cmd == "localize":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        views = []
        for i, v in enumerate(localize_video(args.video, cfg, args.corners)):
            cv2.imwrite(str(out / f"warped_{v.frame_index:06d}.png"), v.warped)
            views.append(v)
            if i + 1 >= args.max:
                break
        save_debug_contact_sheet(views[:: max(1, len(views) // 12)], str(out / "contact_sheet.png"))
        if views:
            cv2.imwrite(str(out / "grid_overlay.png"), draw_grid_overlay(views[0]))
            with open(out / "quality.csv", "w", encoding="utf-8") as f:        # по кадрах: зіставити з відео й підібрати пороги (A8)
                f.write("frame,time_s,quality,occlusion,motion,sharpness,confidence\n")
                for v in views:
                    f.write(f"{v.frame_index},{v.timestamp_s:.2f},{v.quality:.3f},{v.occlusion:.3f},{v.motion:.2f},{v.sharpness:.1f},{v.confidence:.3f}\n")
        print(f"Zapisano {len(views)} klatek w {out}")
        print_localize_summary(views)
    elif args.cmd == "run":
        print(run_pipeline(args.video, cfg, args.out, args.corners))


if __name__ == "__main__":
    main()
