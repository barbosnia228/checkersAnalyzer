# Розмітка кадрів для модуля B (формат і правила)

**Це контракт між A і B.** Без нього датасет не збереться скриптом `scripts/make_dataset.py`.

## 1. Кадри
`python scripts/extract_frames.py data/raw_videos/game01.mp4 --step 15 --out data/frames/game01`
→ `data/frames/game01/game01_000120.jpg`. Ім'я партії = усе до останнього `_`. **Не перейменовувати**: за ним ділимо на train/val/test.

## 2. Що розмічати
Розмічаємо **оригінальний кадр** (не top-down), бо камера збоку і високі шашки на top-down розмазуються.
Бокс = вся видима шашка (від основи до верху), одна рамка на фігуру. Світлі поля фігур не містять.

Класи (YOLO id): `0 white_man`, `1 white_king`, `2 black_man`, `3 black_king`.

## 3. Формат файлу
`data/annotations/<game>/<game>_<frame>.txt`, один рядок на фігуру:
`class x_center y_center width height` -- усе нормовано на 0..1 (ділення на ширину/висоту кадру).
Порожній `.txt` = кадр без фігур (дозволено). **Немає .txt = кадр не розмічений і до датасету не потрапить.**
Інструменти: CVAT / Label Studio / Roboflow -- експорт «YOLO 1.1», потім розкласти файли за схемою вище.

## 4. Перевірка й збирання
```
python scripts/make_dataset.py --check                 # формат розмітки
python scripts/make_dataset.py --test own01            # split за партіями (own01 -- гарантовано у test) + data/yolo/
```
Скрипт ділить **партії**, а не кадри (інакше сусідні кадри однієї партії потраплять і в train, і в test -- витік).
Створює `data/splits.json` -- перенести цей список у `data/README.md` («Поділ даних»), а для звіту взяти кількість кадрів і фігур по класах (друкується скриптом).
Навчання: `yolo detect train data=data/yolo/dataset.yaml model=yolov8n.pt imgsz=960`.
