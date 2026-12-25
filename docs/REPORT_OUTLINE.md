# Структура звіту й чекліст (за `szablon_projektu.pdf` + `Forma raportu PSIO.pdf`)

**Мова звіту: польська** (шаблон польський, предмет «Przetwarzanie Sygnałów i Obrazów», kierunek Informatyka).
Зберіть файл `docs/report/raport.docx` (або LaTeX) -- збирає **A**; кожен пише свій розділ у `docs/report/sections/<літера>_*.md`.

## Розділи шаблону → хто пише

| Розділ | Зміст | Автор |
|---|---|---|
| Strona tytułowa | Tytuł, autorzy, kierunek, przedmiot, prowadzący, data; **місце ~½ A4 на uwagi sprawdzającego** | A |
| Streszczenie | 100-200 слів: cel, problem, metody, najważniejsze wyniki, wnioski; 3-5 słów kluczowych | A (в кінці) |
| 1.1 Charakterystyka problemu | Задача, застосування | A |
| 1.2 Przegląd literatury | Схожі рішення (шахи/шашки з CV, детекція дошки, YOLO), [1], [2,3] | A (+ внески B, C, D) |
| 1.3 Cel pracy | Що робить алгоритм, які дані, які результати | A |
| 2.1 Dane wejściowe | Джерело (URL, ліцензія/дозвіл), кількість відео, роздільність, умови | A (`data/README.md`) |
| 2.2 Metody przetwarzania obrazu | Блок-схема всього методу | A |
| 2.3 Zastosowane algorytmy | Нумеровані формули (1), (2)… + пояснення параметрів | кожен свій підрозділ: **A** локалізація; **B** детекція; **C** відновлення партії; **D** рушій, помилки, стиль |
| 3.1 Wyniki ilościowe | Таблиці (Tabela 1…) з підписами | кожен свою |
| 3.2 Wyniki jakościowe | Рисунки (Rys. 1…) з підписами | кожен свої |
| 3.3 Dyskusja | Ефективність, сильні сторони, обмеження, джерела помилок, порівняння з іншими методами; зайнятість пам'яті/GPU/час | A збирає, всі дають матеріал |
| 4 Wnioski | 3-5 висновків | A |
| Literatura | Єдиний стиль, `[1]` у тексті | A |

## Як у звіті подаємо «Kalibracja kamery» (пункт з PDF не розшифровано)

Рішення команди: тлумачимо як **(i) прив'язку камери до дошки** (кути + гомографія) і **(ii) кольорове калібрування**; внутрішнє калібрування (дисторсія) не робимо, бо відео з інтернету. Це треба сказати у звіті **прямо**, у розділі 2.2/2.3. Чернетка (польською, відредагуйте під ваш текст; номери розділів підставте):

> W opisie projektu pojęcie „kalibracji kamery" nie zostało sprecyzowane. W niniejszej pracy rozumiemy je dwojako: (i) jako wyznaczenie geometrycznego powiązania kamery z płaszczyzną planszy, tj. znalezienie narożników pola gry i estymację transformacji homograficznej H odwzorowującej płaszczyznę planszy na obraz (rozdz. X); (ii) jako kalibrację kolorystyczną, tj. pomiar charakterystycznych barw pól i bierek na pierwszej klatce nagrania, na której znana jest pozycja początkowa, oraz wyznaczenie na tej podstawie progów jasności wykorzystywanych w dalszych etapach (rozdz. Y). Ze względu na wykorzystanie nagrań pochodzących z Internetu, dla których parametry kamery są nieznane, nie wyznaczano wewnętrznych parametrów kamery (macierzy kamery i dystorsji); przyjęto model kamery otworkowej bez istotnej dystorsji.

Що покласти в підтвердження: формула гомографії (1), таблиця похибок кутів (A9), таблиця виміряних кольорів по відео (A3), рисунок «до/після» нормалізації кольору, якщо робили абляцію.

Якщо буде змога -- **спитати викладача одним повідомленням**, чи таке тлумачення його влаштовує (текст запиту -- у `docs/TASKS_A.md`, A3, або в чаті з Claude).

## Чекліст перед здачею (вимоги викладача)
- [ ] **Немає жодного рядка коду і скриншотів виводу програми** в тексті.
- [ ] Кожен алгоритм/функція описана **як нумерована формула** справа `(1)`, `(2)`; під нею -- перелік і пояснення параметрів.
- [ ] Кожен **рисунок і таблиця підписані** (Rys. N / Tabela N) **і згадані в тексті**.
- [ ] Є **проста блок-схема методу** (yEd/Visio) без зайвих деталей на одному рисунку, і/або псевдокод.
- [ ] **Жодного поняття без означення** або без посилання на літературу при першому згадуванні.
- [ ] Описано **що своє, а що запозичене** (бібліотеки, Roboflow-набори, моделі) -- з цитуванням.
- [ ] Розділ «Wyniki»: точності **з формулами**, оцінка, порівняння з іншими методами, час/пам'ять/GPU.
- [ ] Перевірка **оригінальності** своєї ідеї: схожість і відмінності з наявними рішеннями.
- [ ] Звіт описує **метод**, який людина зі знанням аналізи зображень може **відтворити без вашого коду**. Код -- лише додаток.
- [ ] Посилання на літературу в тексті: `[1]` або `[2,3]` у рядку.
- [ ] Місце на коментарі викладача (~½ сторінки) на початку.
- [ ] Чесно описані **обмеження й збої** (рухома камера, блітц, зайві дошки): це оцінюється позитивно.

## Нумерація (щоб не плутатись)
Формули -- наскрізні `(1)…(N)`; рисунки й таблиці -- наскрізні. Заводьте таблицю `docs/report/numbering.md`, куди кожен заносить свої номери, поки не збираємо документ.
