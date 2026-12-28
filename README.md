# Warcaby Analyzer

Проєкт з предмета **Przetwarzanie Sygnałów i Obrazów**:
*Automatyczna analiza strategii i błędów graczy w warcaby na podstawie nagrania z kamery.*

Відео партії **російських шашок 8×8** → відновлена партія (PDN) → аналіз ходів рушієм → помилки → стиль гри → звіт.

```
video ──A──▶ BoardView ──B──▶ BoardState ──C──▶ Game (PDN) ──D──▶ errors · style · report
     дошка         фігури            партія + правила          аналіз
```

## Швидкий старт

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest -q                                               # усе має бути зелене
python -m warcaby.cli corners data/raw_videos/game01.mp4 --start 10     # сам знаходить дошку, зберігає JSON і картинку-перевірку
python -m warcaby.cli localize data/raw_videos/game01.mp4 --start 10    # вирівняні кадри у outputs/localize/
```

## Хто за що відповідає

| | Модуль | Папка | Пункти з `warcaby.pdf` | Задачі |
|---|---|---|---|---|
| **A** | Дошка (кути, гомографія, сегментація), **калібрування (в нашому тлумаченні: прив'язка до дошки + кольорове)**; **інтеграція і звіт** | `src/warcaby/board_localization/`, `pipeline.py`, `docs/report/` | Етап 1; Ел. 1, 2, 3 | [TASKS_A](docs/TASKS_A.md) |
| **B** | Детекція фігур, датасет, ML, метрики | `src/warcaby/detection/` | Етап 2; Ел. 4, 9, 10 | [TASKS_B](docs/TASKS_B.md) |
| **C** | Правила, відновлення партії, трекінг, події | `src/warcaby/game/` | Етап 3; Ел. 5, 6 | [TASKS_C](docs/TASKS_C.md) |
| **D** | Рушій, помилки, стиль гри, візуалізація | `src/warcaby/analysis/` | Етапи 4, 5, 6; Ел. 7, 8 | [TASKS_D](docs/TASKS_D.md) |

## Структура

```
configs/            default.yaml -- параметри усіх модулів
data/               raw_videos/ frames/ annotations/ pdn/ calibration/   (великі файли НЕ в git)
docs/               INTERFACES.md · RULES.md · DATA_SOURCES.md · TASKS_*.md · REPORT_OUTLINE.md · report/
models/ outputs/    ваги та результати (НЕ в git)
notebooks/          експерименти
scripts/            extract_frames.py · calibrate_camera.py
src/warcaby/
    types.py        ★ СПІЛЬНІ КОНТРАКТИ -- не міняти без обговорення
    video_io.py
    board_localization/   A
    detection/            B
    game/                 C
    analysis/             D
    pipeline.py cli.py    A
tests/              synthetic.py (генератор дошки) · test_*.py
```

## Правила роботи в репозиторії

1. **Контракти в `types.py` і `docs/INTERFACES.md` -- закон.** Хочете змінити формат -- пишіть у чат команди, міняємо разом.
2. Кожен працює у своїй папці й гілці (`a/…`, `b/…`, `c/…`, `d/…`). У `main` -- тільки через merge, коли `pytest` зелений.
3. **До кожної публічної функції -- хоча б один тест**, що запускається без відео (є `tests/synthetic.py`).
4. Відео й ваги не комітимо (див. `.gitignore`). Список джерел даних і ліцензій веде A у `data/README.md`.
5. **У звіті немає коду.** Усе, що модуль робить, описується як метод: схема, формули (1), (2)…, параметри. Тож кожен ведіть нотатки до свого розділу (див. `docs/REPORT_OUTLINE.md`).

## Важливі рішення команди
- **Дані:** основні відео з інтернету (правила вибору, ліцензії -- `docs/DATA_SOURCES.md`); еталонний PDN переписуємо вручну.
- **Правила:** російські шашки 8×8 (`docs/RULES.md`).
- **«Kalibracja kamery»** у PDF не розшифровано; тлумачимо як (1) прив'язку камери до дошки (кути + гомографія) і (2) кольорове калібрування під відео. Внутрішнє калібрування (дисторсія) -- опційно для власної камери. Формулювання для звіту -- `docs/REPORT_OUTLINE.md`.
- **Косі камери:** B детектує на оригінальному кадрі, а не на «виді зверху» (`BoardView.original`).

## Етапи працюючого стану

- ✅ Каркас, контракти, генератор синтетичних даних, тести (30 зелених)
- ✅ A: **автоматичний пошук доски без кліків** (`grid_detect.py`, перевірено на 3 реальних кадрах), гомографія, сегментація, повна авто-орієнтація (колір клітинок + положення фігур), кольорове калібрування, CLI `corners` і `localize`
- ⬜ A: оцінка точності на всіх відео (A9), трекінг кутів для рухомої камери, інтеграція
- ⬜ B, C, D: заглушки з docstring-ами (`NotImplementedError`), що пояснюють, що робити
