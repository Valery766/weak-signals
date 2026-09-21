"""Клиент OpenAlex.

Тарифы (проверено 9 сентября 2026 на help.openalex.org/access/example-costs):
  без ключа            $0.10 в день
  с бесплатным ключом  $1.00 в день  (~10 000 вызовов list/filter)
  list + filter        $0.10 за 1000 вызовов
  полнотекстовый поиск $1.00 за 1000 вызовов
  получение одной сущности — бесплатно
Отсюда стратегия: скачиваем корпус области ОДИН раз постранично по 200 записей,
все временные ряды по терминам считаем локально, без запроса на каждый термин.

Кончился бюджет — источник НЕ замолкает молча. Молчаливый отказ опаснее
ошибки: пустой ряд неотличим от «о технологии никто не пишет», в признаки
уходят нули, а ряд arXiv по умолчанию идёт через индекс OpenAlex —
обнуляются сразу два самых сильных положительных предиктора модели.

Порядок действий при `429 Insufficient budget` (правка 21.09.2026):

1. **Ключ исчерпан — пробуем анонимный пул.** У пула СВОЙ дневной бюджет,
   и это не предположение, а замер заголовков в один и тот же момент
   (21.09.2026, 04:30 МСК): с ключом `x-ratelimit-limit-usd: 1`,
   `remaining-usd: 0` → 429; без ключа `limit-usd: 0.1`,
   `remaining-usd: 0.0979` → 200. Запись 17.09.2026 «пул отвечает тем же
   429» описывала день, когда кончились ОБА бюджета (они сбрасываются
   в полночь UTC одновременно), и была ошибочно обобщена в правило.
2. **Откат громкий, а не тихий.** Переход печатается предупреждением и
   виден в `/api/health` (`режим: анонимный пул`): бюджет там в десять раз
   меньше ($0.10 против $1.00 в день), это режим доживания прогона, а не
   штатная работа. Так исходное требование «не маскировать отказ»
   соблюдено: маскировка — это молчание, а не работающий запасной путь.
3. **Отказал и пул — источник недоступен.** `OpenAlexUnavailable`,
   предупреждение в лог и запрет на дальнейшие запросы в этом прогоне
   (нули в кэш при этом не попадают: коннекторы кэшируют только успешные
   ответы, см. `ws.sources.openalex_src`).

Откат выключается `OPENALEX_ANON_FALLBACK=0` — на случай, когда анонимный
пул нужно беречь для другой задачи на том же адресе.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Iterator

import httpx

log = logging.getLogger(__name__)
BASE = "https://api.openalex.org"

WORK_FIELDS = ",".join([
    "id",
    "title",
    "publication_year",
    "type",
    "cited_by_count",
    "primary_topic",
    "topics",
    "keywords",
    "authorships",
    "primary_location",
    "abstract_inverted_index",
])


# Пауза между успешными запросами без ключа: вежливый темп для анонимного пула.
ANON_PAUSE_S = float(os.getenv("OPENALEX_ANON_PAUSE_S", "0.15"))


# Состояние ключа на весь процесс. В OpenAlex ходит не только клиент этого
# модуля: коннектор arXiv берёт свой ряд через индекс OpenAlex тем же ключом,
# напрямую. Без общего состояния получается худшее из двух — один уже перешёл
# на анонимный пул и считает ряды, а второй продолжает получать 429 с
# исчерпанным ключом и молча отдаёт пустоту по самым сильным признакам модели.
_KEY_STATE: dict[str, str] = {}


def key_exhausted() -> str:
    """Причина, если бюджет ключа кончился в этом процессе; иначе пустая строка."""
    return _KEY_STATE.get("причина", "")


def note_key_exhausted(reason: str) -> None:
    """Отметить исчерпание ключа для всех, кто ходит в OpenAlex в этом процессе."""
    if not _KEY_STATE.get("причина"):
        _KEY_STATE["причина"] = reason


def reset_key_state() -> None:
    """Забыть отметку (нужно автотестам и длинным процессам после полуночи UTC)."""
    _KEY_STATE.clear()


def credentials(params: dict) -> dict:
    """Дописать к параметрам запроса контакт и — пока бюджет жив — ключ.

    Единственное место, где решается «идти с ключом или без»: им пользуются
    и клиент этого модуля, и коннектор arXiv.
    """
    p = dict(params)
    p.setdefault("mailto", os.getenv("OPENALEX_MAILTO") or "")
    if not p.get("mailto"):
        p.pop("mailto", None)
    key = os.getenv("OPENALEX_API_KEY") or ""
    if key and not (key_exhausted() and _anon_fallback_on()):
        p["api_key"] = key
    return p


def _anon_fallback_on() -> bool:
    """Разрешён ли откат с исчерпанного ключа на анонимный пул.

    Читается при каждом обращении, а не один раз на импорте: прогоны
    запускаются из одного процесса с разными настройками окружения.
    """
    return os.getenv("OPENALEX_ANON_FALLBACK", "1").strip().lower() not in {"0", "нет", "no", "false"}


class OpenAlexUnavailable(RuntimeError):
    """Источник не ответил: запросы платные, а бюджета нет.

    Отдельный тип нужен, чтобы вызывающий отличал два разных факта:
    «OpenAlex ответил, публикаций нет» (пустой ряд — это результат) и
    «OpenAlex не ответил» (ряда нет вовсе, и нули писать нельзя ни в
    признаки, ни в кэш).
    """


def _budget_exhausted(headers) -> bool:
    """429 из-за денег, а не из-за частоты: не осталось ни дневного,
    ни предоплаченного бюджета (заголовки OpenAlex x-ratelimit-*-usd)."""
    def num(name: str) -> float:
        try:
            return float(headers.get(name, "") or "nan")
        except ValueError:
            return float("nan")
    daily, prepaid = num("x-ratelimit-remaining-usd"), num("x-ratelimit-prepaid-remaining-usd")
    known = [v for v in (daily, prepaid) if v == v]      # без NaN
    return bool(known) and all(v <= 0 for v in known)


def _no_budget(resp) -> bool:
    """Тот самый отказ «денег нет»: по заголовкам или по тексту ответа.

    Анонимный пул заголовки x-ratelimit-*-usd отдаёт не всегда, но в теле
    пишет «Insufficient budget. This request costs $0.001 but you only have
    $0 remaining», поэтому смотрим и туда.
    """
    if _budget_exhausted(getattr(resp, "headers", {}) or {}):
        return True
    try:
        return "insufficient budget" in (resp.text or "").lower()
    except Exception:  # noqa: BLE001 — тело может быть нечитаемым, это не повод падать
        return False


class OpenAlex:
    def __init__(self, api_key: str | None = None, mailto: str | None = None,
                 timeout: float = 60.0):
        self.api_key = api_key or os.getenv("OPENALEX_API_KEY") or ""
        self.mailto = mailto or os.getenv("OPENALEX_MAILTO") or ""
        self.client = httpx.Client(timeout=timeout, headers={
            "User-Agent": f"weak-signals/0.1 (mailto:{self.mailto})"
        })
        self.calls = 0
        self.cost_usd = 0.0
        # Пусто — источник рабочий; иначе здесь причина недоступности на
        # русском, и она же уходит в лог, в предупреждение прогона и в CSV.
        self.unavailable = ""
        # Пусто — работаем штатно; иначе причина перехода на анонимный пул.
        # Ключ при этом НЕ стирается: он понадобится в следующем прогоне,
        # после полуночи UTC, и по нему видно, что откат был именно с ключа.
        self.degraded = ""
        self._anon_mode = False

    @property
    def anonymous(self) -> bool:
        """Идут ли запросы без ключа — потому что его нет или он исчерпан."""
        return self._anon_mode or not self.api_key or bool(key_exhausted() and _anon_fallback_on())

    def _params(self, extra: dict) -> dict:
        p = dict(extra)
        if self.api_key and not self.anonymous:
            p["api_key"] = self.api_key
        if self.mailto:
            p["mailto"] = self.mailto
        return p

    def _go_anonymous(self, reason: str) -> None:
        """Перейти на анонимный пул и сказать об этом вслух — и всем в процессе."""
        self._anon_mode = True
        self.degraded = reason
        note_key_exhausted(reason)
        log.warning("OpenAlex: %s", reason)

    def _mark_unavailable(self, reason: str) -> None:
        """Пометить источник недоступным до конца прогона и сказать об этом вслух."""
        if not self.unavailable:
            self.unavailable = reason
            log.warning("OpenAlex недоступен: %s", reason)

    def _get(self, path: str, params: dict, retries: int = 4) -> dict:
        # Бюджет кончился один раз — кончился для всего прогона. Без этого
        # 100 терминов × десяток запросов упираются в один и тот же 429 с
        # паузами, а результат всё равно один: источника нет.
        if self.unavailable:
            raise OpenAlexUnavailable(f"OpenAlex {path} не ответил: {self.unavailable}")
        last = None
        # Счётчик попыток ведём вручную: смена режима на анонимный пул —
        # это не неудачная попытка, а другой способ задать тот же вопрос,
        # и тратить на неё одну из четырёх попыток нельзя.
        attempt = 0
        while attempt < retries:
            try:
                r = self.client.get(BASE + path, params=self._params(params))
                self.calls += 1
                cost = r.headers.get("x-ratelimit-cost-usd")
                if cost:
                    try:
                        self.cost_usd += float(cost)
                    except ValueError:
                        pass
                if r.status_code == 200:
                    if self.anonymous and ANON_PAUSE_S:
                        time.sleep(ANON_PAUSE_S)
                    return r.json()
                if r.status_code == 429 and _no_budget(r) and not self._anon_mode \
                        and self.api_key and _anon_fallback_on():
                    # Бюджет ключа кончился, но у анонимного пула он свой.
                    # Повторяем ТОТ ЖЕ запрос без ключа: научные признаки
                    # важнее того, что дальше прогон пойдёт на меньшем лимите.
                    self._go_anonymous(
                        "бюджет ключа OPENALEX_API_KEY исчерпан"
                        f" (сброс через {r.headers.get('x-ratelimit-reset', '?')} с)"
                        " — продолжаю через анонимный пул: у него свой дневной"
                        " бюджет, вдесятеро меньше ($0.10 против $1.00), то есть"
                        " режим доживания прогона, а не штатная работа")
                    continue
                if r.status_code == 429 and _no_budget(r):
                    # Денег нет ни у ключа, ни у пула. Отката больше нет —
                    # честно помечаем источник недоступным.
                    where = ("анонимного пула (бюджет ключа кончился раньше)" if self._anon_mode
                             else "ключа OPENALEX_API_KEY" if self.api_key
                             else "анонимного пула (ключ не задан)")
                    self._mark_unavailable(
                        f"HTTP 429 «Insufficient budget» — исчерпан бюджет {where}"
                        f" (сброс через {r.headers.get('x-ratelimit-reset', '?')} с)."
                        " Пополните бюджет ключа и повторите прогон: научные признаки"
                        " (публикации OpenAlex и препринты arXiv) без него не считаются")
                    raise OpenAlexUnavailable(f"OpenAlex {path} не ответил: {self.unavailable}")
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(2 ** attempt)
                    last = f"HTTP {r.status_code}"
                    attempt += 1
                    continue
                r.raise_for_status()
                attempt += 1
            except httpx.RequestError as exc:
                last = str(exc)
                time.sleep(2 ** attempt)
                attempt += 1
        raise RuntimeError(f"OpenAlex {path} не ответил: {last}")

    def remaining(self) -> dict:
        """Остаток дневного лимита (по заголовкам последнего ответа).

        Этой командой проверяют готовность стенда перед прогоном, поэтому она
        отвечает не только цифрами: `доступен: False` и причина — когда денег
        уже нет, `режим: анонимный пул` — когда кончился ключ, но прогон
        продолжится на меньшем бюджете. Проверка готовности обязана показывать
        остаток того пула, которым СЕЙЧАС пользуется клиент, поэтому при
        исчерпанном ключе она переспрашивает анонимно — как это сделает и
        любой рабочий запрос.
        """
        r = self.client.get(BASE + "/works", params=self._params({"per_page": 1}))
        self.calls += 1
        if r.status_code == 429 and _no_budget(r) and not self._anon_mode \
                and self.api_key and _anon_fallback_on():
            self._go_anonymous(
                "бюджет ключа OPENALEX_API_KEY исчерпан"
                f" (сброс через {r.headers.get('x-ratelimit-reset', '?')} с)"
                " — продолжаю через анонимный пул: у него свой дневной бюджет,"
                " вдесятеро меньше ($0.10 против $1.00)")
            r = self.client.get(BASE + "/works", params=self._params({"per_page": 1}))
            self.calls += 1
        h = r.headers
        if r.status_code == 429 and _no_budget(r):
            where = ("анонимного пула (бюджет ключа кончился раньше)" if self._anon_mode
                     else "ключа" if self.api_key else "анонимного пула")
            self._mark_unavailable(f"HTTP 429 «Insufficient budget» — бюджет {where} исчерпан")
        return {
            "limit": h.get("x-ratelimit-limit"),
            "remaining": h.get("x-ratelimit-remaining"),
            "remaining_usd": h.get("x-ratelimit-remaining-usd"),
            "доступен": not self.unavailable,
            "причина": self.unavailable or None,
            "режим": "анонимный пул" if self.anonymous else "ключ",
            "деградация": self.degraded or None,
        }

    def year_counts(self, search: str, field: str = "title_and_abstract.search") -> dict[int, int]:
        """Годовой ряд для поискового выражения. Один вызов."""
        data = self._get("/works", {
            "filter": f"{field}:{search}",
            "group_by": "publication_year",
            "per_page": 200,
        })
        out = {}
        for g in data.get("group_by", []):
            if str(g["key"]).isdigit():
                out[int(g["key"])] = g["count"]
        return out

    def topics_search(self, query: str, per_page: int = 10) -> list[dict]:
        """Поиск тем OpenAlex по свободному запросу пользователя."""
        data = self._get("/topics", {"search": query, "per_page": per_page})
        return data.get("results", [])

    def iter_works(self, filters: str, per_page: int = 200,
                   max_records: int | None = None,
                   select: str = WORK_FIELDS) -> Iterator[dict]:
        """Постраничная выгрузка работ курсором. per_page=200 — максимум OpenAlex."""
        cursor = "*"
        fetched = 0
        while cursor:
            data = self._get("/works", {
                "filter": filters,
                "per_page": per_page,
                "cursor": cursor,
                "select": select,
            })
            results = data.get("results", [])
            if not results:
                return
            for w in results:
                yield w
                fetched += 1
                if max_records and fetched >= max_records:
                    return
            cursor = data.get("meta", {}).get("next_cursor")

    def count(self, filters: str) -> int:
        data = self._get("/works", {"filter": filters, "per_page": 1})
        return data.get("meta", {}).get("count", 0)


def abstract_text(inverted: dict | None) -> str:
    """Восстановление текста аннотации из inverted index OpenAlex."""
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)
