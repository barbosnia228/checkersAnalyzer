"""CLI:  python -m warcaby.cli <команда> ...

  localize  відео -> warped-кадри (debug для модуля A; працює вже зараз)
  run       повний пайплайн відео -> PDN -> звіт (працює, коли готові B, C, D)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .pipeline import load_config, localize_video, run_pipeline, save_debug_contact_sheet


def main() -> None:
    ap = argparse.ArgumentParser(prog="warcaby")
    ap.add_argument("--config", default="configs/default.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    loc = sub.add_parser("localize", help="debug: зберегти warped-кадри")
    loc.add_argument("video")
    loc.add_argument("--out", default="outputs/localize")
    loc.add_argument("--corners", default=None, help="JSON з кутами (створиться, якщо вибирати мишею)")
    loc.add_argument("--max", type=int, default=40, help="макс. кількість кадрів")

    run = sub.add_parser("run", help="повний пайплайн")
    run.add_argument("video")
    run.add_argument("--out", default="outputs")
    run.add_argument("--corners", default=None)

    args = ap.parse_args()
    cfg = load_config(args.config)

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
        print(f"Zapisano {len(views)} klatek w {out}")
    elif args.cmd == "run":
        print(run_pipeline(args.video, cfg, args.out, args.corners))


if __name__ == "__main__":
    main()
