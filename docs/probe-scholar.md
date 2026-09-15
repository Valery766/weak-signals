# Прогон коннекторов: наука, патенты, энциклопедия

Запуск: 2026-09-15 11:43 (МСК), сеть — РФ, кэш пустой.
Термины: optical circuit switching, federated learning, orbital data center. Годы: 2016–2026.

## Что не работает и какие компромиссы приняты

| Источник | Симптом | Что сделано |
|---|---|---|
| arXiv Atom API | `HTTP 429 Rate exceeded` на любой запрос с этого IP, включая `search_query=all:electron`. Ответ приходит через ~16 с, то есть каждая неудачная попытка дорогая. Один раз тот же запрос с браузерным User-Agent прошёл, при повторе — снова 429, значит режет по IP, а не по UA | три попытки (обычный UA → браузерный), пауза 3 с между вызовами по правилам arXiv; после первого отказа в прогоне коннектор помечает себя заблокированным и берёт **тот же корпус arXiv через индекс OpenAlex** (`primary_location.source.id:S4306400194`). В `extra["via"]="openalex"` это помечено |
| EPO SPARQL, `FILTER(CONTAINS(LCASE(?title), …))` | таймаут: 60 с, пустое тело (curl code 000) — подтверждает research/03 §4.4 | полнотекстовый индекс jena-text: `(?s ?score) text:query (patent:titleOfInvention "\"фраза\"" N)` — 0.3–0.6 с вместо таймаута |
| EPO, булев поиск | `optical AND circuit AND switching` → 0 результатов, `+optical +circuit` → HTTP 500, без кавычек слова объединяются по ИЛИ («optical circuit switching» = 49 966 = счётчик слова «optical») | ищем строго точной фразой по названию ИЛИ реферату (оба поля проиндексированы), «почти совпадения» осознанно не ловим |
| Crossref, `sort=published&order=desc` | наверх всплывают записи с датой из будущего (2029 год у издателя) и мусор по bag-of-words: по запросу «optical circuit switching» — офтальмологическая статья | серверный `filter=until-pub-date:<сегодня>`, затем выборка по релевантности с запасом, отсев «все слова термина есть в названии» и только потом сортировка по дате |
| `~/Library/Caches/weak-signals` | macOS вычистил каталог прямо посреди первого прогона: `FileNotFoundError` на записи через минуту после успешного создания | `sources/_cache.py::SafeCache` пересоздаёт каталог на каждой записи и гасит любую ошибку ввода-вывода в предупреждение |

## «optical circuit switching»

### arXiv — препринт, доверие 1

- ряд по годам (55.06 с): `2016:1 2017:0 2018:0 2019:0 2020:2 2021:1 2022:5 2023:5 2024:4 2025:9 2026:22`
- поиск (1.46 с): найдено 3
  - `2026-08-04` [Zero-change foundry compatible silicon photonics MEMS optical switch](https://doi.org/10.48550/arxiv.2608.03146) — en, препринт
  - `2026-08-01` [Shiftfly: Scaling the Accelerator Interconnect Past the Pod with a Shift-Routed Optical Tier](https://doi.org/10.48550/arxiv.2608.00897) — en, препринт

  > arXiv API отдал 429 — данные взяты через индекс OpenAlex.

### Crossref — публикация, доверие 1

- ряд по годам (20.65 с): `2016:48333 2017:50187 2018:50757 2019:52950 2020:52378 2021:55115 2022:57885 2023:62926 2024:66700 2025:71410 2026:52177`
- поиск (3.71 с): найдено 5
  - `2026-07-01` [Multicast-Capable Optical Circuit Switching: When Optical Multicasting Benefits Collective Communications?](https://doi.org/10.1109/icocn70692.2026.11656237) — en, публикация
  - `2026-04-11` [Latency-aware path-feasibility selection for optical circuit switching in data-center networks](https://doi.org/10.1117/1.oe.65.4.048103) — en, публикация

### EPO — патент, доверие 1

- ряд по годам (0.52 с): `2016:0 2017:0 2018:0 2019:0 2020:0 2021:0 2022:0 2023:0 2024:0 2025:0 2026:0`
- поиск (0.45 с): найдено 0

### Wikipedia — энциклопедия, доверие 2

- ряд по годам (0.0 с): `—`
- поиск (0.84 с): найдено 0

  - профиль: en=False ru=False создана=None просмотров за 12 мес=0
  - описание: —

## «federated learning»

### arXiv — препринт, доверие 1

- ряд по годам (0.44 с): `2016:5 2017:5 2018:44 2019:162 2020:564 2021:1002 2022:1158 2023:1485 2024:1679 2025:1400 2026:1967`
- поиск (0.72 с): найдено 5
  - `2026-09-11` [MPT: Missing Prototype Tracking via Barycentric Reconstruction in Vehicular Federated Learning](https://doi.org/10.48550/arxiv.2609.12771) — en, препринт
  - `2026-09-11` [Hidden in Rounds: Predicting the Time Cost of 802.11 Contention in Federated Learning](https://doi.org/10.48550/arxiv.2609.12903) — en, препринт

  > arXiv API отдал 429 — данные взяты через индекс OpenAlex.

### Crossref — публикация, доверие 1

- ряд по годам (21.56 с): `2016:55031 2017:69579 2018:86634 2019:112587 2020:142047 2021:180037 2022:213658 2023:259514 2024:300185 2025:366062 2026:272609`
- поиск (2.84 с): найдено 5
  - `2026-01-01` [Blockchain-enabled federated learning](https://doi.org/10.1016/b978-0-44-344433-3.00018-6) — en, публикация
  - `2026-01-01` [Centralized versus decentralized federated learning](https://doi.org/10.1016/b978-0-44-344433-3.00008-3) — en, публикация

### EPO — патент, доверие 1

- ряд по годам (0.55 с): `2016:0 2017:0 2018:0 2019:1 2020:2 2021:11 2022:23 2023:86 2024:71 2025:97 2026:68`
- поиск (0.47 с): найдено 5
  - `2026-09-09` [METHOD FOR PERFORMING FEDERATED LEARNING IN WIRELESS COMMUNICATION SYSTEM, AND APPARATUS THEREFOR](http://data.epo.org/linked-data/data/publication/EP/4439409/B1/-) — en, патент
  - `2026-09-09` [FEDERATED LEARNING SOLUTIONS FOR MACHINE LEARNING](http://data.epo.org/linked-data/data/publication/EP/4526810/B1/-) — en, патент

### Wikipedia — энциклопедия, доверие 2

- ряд по годам (0.0 с): `—`
- поиск (1.38 с): найдено 1
  - `2019-06-08` [Federated learning](https://en.wikipedia.org/wiki/Federated_learning) — en, энциклопедия

  - профиль: en=True ru=False создана=2019-06-08 просмотров за 12 мес=127267
  - описание: Federated learning (also known as collaborative learning) is a machine learning technique in a setting where multiple entities (often called clients) collaboratively train a model while keeping their 

## «orbital data center»

### arXiv — препринт, доверие 1

- ряд по годам (0.7 с): `2016:0 2017:0 2018:0 2019:0 2020:0 2021:0 2022:0 2023:0 2024:0 2025:2 2026:12`
- поиск (0.59 с): найдено 4
  - `2026-08-27` [Operations, Maintenance, and Industrial Scaling of MW-Class Orbital Data Centers](https://arxiv.org/abs/2608.27499) — en, препринт
  - `2026-08-24` [Korean Space Collision Environment Assessment Framework Based on 3D-Cell Model](https://arxiv.org/abs/2608.22877) — en, препринт

  > arXiv API отдал 429 — данные взяты через индекс OpenAlex.

### Crossref — публикация, доверие 1

- ряд по годам (25.14 с): `2016:117120 2017:129798 2018:142472 2019:160087 2020:179382 2021:200870 2022:213319 2023:304541 2024:264528 2025:298881 2026:201246`
- поиск (3.54 с): найдено 4
  - `2026-07-01` [The Orbital Data Center Fever Dream: Why the Stars—and the Math—won't Align for Space Compute Anytime Soon](https://doi.org/10.1109/mspec.2026.11595937) — en, публикация
  - `2025-03-01` [Retrospective Evaluation of Clinical, Demographic, and Radiological Data of Orbital Lymphoma Patients: A Singl](https://doi.org/10.14744/bej.2024.84829) — en, публикация

### EPO — патент, доверие 1

- ряд по годам (0.54 с): `2016:0 2017:0 2018:0 2019:0 2020:0 2021:0 2022:0 2023:0 2024:0 2025:0 2026:0`
- поиск (0.4 с): найдено 0

### Wikipedia — энциклопедия, доверие 2

- ряд по годам (0.0 с): `—`
- поиск (1.38 с): найдено 1
  - `2025-12-12` [Space-based data center](https://en.wikipedia.org/wiki/Space-based_data_center) — en, энциклопедия

  - профиль: en=True ru=False создана=2025-12-12 просмотров за 12 мес=97853
  - описание: Space-based data centers or orbital AI infrastructure are proposed concepts to build AI data centers in the sun-synchronous orbit or other orbits using space-based solar power. Space-based edge comput

## Времена ответа (с)

| термин | источник | метод | секунд | ошибка |
|---|---|---|---|---|
| optical circuit switching | arXiv | year_counts | 55.06 | — |
| optical circuit switching | arXiv | search | 1.46 | — |
| optical circuit switching | Crossref | year_counts | 20.65 | — |
| optical circuit switching | Crossref | search | 3.71 | — |
| optical circuit switching | EPO | year_counts | 0.52 | — |
| optical circuit switching | EPO | search | 0.45 | — |
| optical circuit switching | Wikipedia | year_counts | 0.0 | — |
| optical circuit switching | Wikipedia | search | 0.84 | — |
| federated learning | arXiv | year_counts | 0.44 | — |
| federated learning | arXiv | search | 0.72 | — |
| federated learning | Crossref | year_counts | 21.56 | — |
| federated learning | Crossref | search | 2.84 | — |
| federated learning | EPO | year_counts | 0.55 | — |
| federated learning | EPO | search | 0.47 | — |
| federated learning | Wikipedia | year_counts | 0.0 | — |
| federated learning | Wikipedia | search | 1.38 | — |
| orbital data center | arXiv | year_counts | 0.7 | — |
| orbital data center | arXiv | search | 0.59 | — |
| orbital data center | Crossref | year_counts | 25.14 | — |
| orbital data center | Crossref | search | 3.54 | — |
| orbital data center | EPO | year_counts | 0.54 | — |
| orbital data center | EPO | search | 0.4 | — |
| orbital data center | Wikipedia | year_counts | 0.0 | — |
| orbital data center | Wikipedia | search | 1.38 | — |
