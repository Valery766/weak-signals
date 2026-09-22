"""Ночной прогрев кэшей стенда через публичный API.

Запускается на самой ВМ по таймеру systemd (`deploy/ws-warmup.timer`) и гоняет
шесть областей ТЗ по одному запросу за раз. Смысл: к утру все ряды по годам,
документы источников и ответы модели лежат в кэше `/srv/ws-data`, и запрос
жюри по любой из шести областей отвечает за десятки секунд, а не за минуты.

    python3 tools/stand_warmup.py --base-url https://signals.digital-projects.tech \
        --log /srv/ws-data/warmup.log

Запросы идут по одному и через ту же очередь, что и запросы жюри: если эксперт
работает со стендом ночью, прогрев займёт вторую дорожку пула, а не вытеснит
его. Повтор формулировки, которую только что спрашивал эксперт, дедупликация
отдаст мгновенно — платного прогона не будет.

Коды выхода: 0 — все области прогреты, 1 — часть не прогрелась, 2 — стенд не
отвечает (для systemd это `failed`, и сбой виден в `systemctl list-timers`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stand_loadtest import QUERIES, Stand  # noqa: E402

LOG_MAX_BYTES = 2_000_000          # держим лог небольшим: диск ВМ — 30 ГБ на всё
LOG_KEEP_LINES = 3_000


def now() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")


def parse_window(value: str) -> tuple[int, int]:
    """«02:00-06:00» → (120, 360): границы окна в минутах от полуночи.

    Окно может переходить через полночь («23:00-05:00») — тогда начало больше
    конца, и проверка считает это двумя отрезками.
    """
    try:
        left, right = value.split("-", 1)
        out = []
        for part in (left, right):
            hh, mm = part.strip().split(":", 1)
            hours, minutes = int(hh), int(mm)
            if not (0 <= hours <= 23 and 0 <= minutes <= 59):
                raise ValueError(part)
            out.append(hours * 60 + minutes)
        return out[0], out[1]
    except (ValueError, IndexError) as exc:
        raise argparse.ArgumentTypeError(
            f"окно задаётся как ЧЧ:ММ-ЧЧ:ММ, получено {value!r}") from exc


def in_window(window: tuple[int, int], minutes: int) -> bool:
    """Попадает ли момент (минут от полуночи) в окно."""
    start, end = window
    if start <= end:
        return start <= minutes < end
    return minutes >= start or minutes < end      # окно через полночь


def write_summary(path: str | None, summary: dict, journal: "Journal") -> None:
    """Записать машинную сводку последнего прогона.

    Сводку пишем и тогда, когда прогрев не состоялся. Иначе
    `warmup-last.json` показывал бы вчерашний успех и выглядел бы
    благополучно как раз в те дни, когда прогрева не было вовсе.
    """
    if not path:
        return
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    except OSError as exc:
        journal.say(f"не удалось записать сводку {path}: {exc}")


class Journal:
    """Лог прогрева: в файл и на экран, с обрезкой по размеру."""

    def __init__(self, path: str | None) -> None:
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._rotate()

    def _rotate(self) -> None:
        try:
            if self.path.exists() and self.path.stat().st_size > LOG_MAX_BYTES:
                tail = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
                self.path.write_text("\n".join(tail[-LOG_KEEP_LINES:]) + "\n", encoding="utf-8")
        except OSError as exc:            # лог не должен ломать прогрев
            print(f"не удалось обрезать лог: {exc}", file=sys.stderr)

    def say(self, message: str) -> None:
        line = f"{now()} {message}"
        print(line, flush=True)
        if self.path:
            try:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            except OSError as exc:
                print(f"не удалось записать лог: {exc}", file=sys.stderr)


def _attempt(stand: Stand, text: str, wait_s: float, force: bool,
             openalex_max: int | None = None, deep: bool = False) -> dict:
    """Одна попытка прогрева области: поставить задание и дождаться итога."""
    t0 = time.time()
    reply = stand.submit(text, force=force, openalex_max=openalex_max, deep=deep)
    if reply.status != 200 or not reply.data.get("job_id"):
        return {"запрос": text, "итог": "отказ", "код": reply.status,
                "сообщение": reply.detail, "секунд": round(time.time() - t0, 1)}
    job_id = reply.data["job_id"]
    dedup = bool(reply.data.get("deduplicated"))
    final, _ = stand.wait(job_id, limit=wait_s, poll=5.0)
    stats = ((final.data.get("result") or {}).get("stats") or {})
    return {"запрос": text, "job_id": job_id, "итог": final.data.get("status") or "нет ответа",
            "дедупликация": dedup, "секунд": round(time.time() - t0, 1),
            "документов": stats.get("documents"), "кандидатов": stats.get("candidates"),
            "включено": stats.get("included"), "ошибка": final.data.get("error")}


def warm(stand: Stand, queries: list[str], journal: Journal, wait_s: float = 1500.0,
         force: bool = False, pause_s: float = 5.0, retries: int = 1,
         retry_pause_s: float = 30.0, openalex_max: int | None = None,
         deep: bool = False) -> dict:
    """Прогнать список запросов по одному. Возвращает сводку по каждой области.

    Неудачную область пробуем ещё раз (`retries`). Это не упрямство, а прямое
    следствие того, как устроен предел времени: прогон, превысивший его,
    помечается ошибкой, но продолжает считаться в фоне. Повтор прицепляется к
    нему дедупликацией и дожидается того же результата, ничего не пересчитывая;
    а если прогон всё-таки сорвался, вторая попытка идёт уже по прогретым за
    первую источникам. Без повтора ночной прогрев оставлял область холодной —
    и утром на неё попадало жюри.
    """
    def report(i: int, row: dict, tail: str = "") -> str:
        """Одна строка лога по области — так, чтобы сбой читался с первого взгляда."""
        head = f"[{i}/{len(queries)}]"
        if row["итог"] == "отказ":
            return f"{head} ОТКАЗ {row.get('код')}: {row['запрос']} — {row.get('сообщение')}{tail}"
        if row["итог"] != "done":
            return (f"{head} {row['итог']}: {row['запрос']} — {row.get('ошибка')} "
                    f"(за {row['секунд']} с){tail}")
        mark = "из кэша" if row.get("дедупликация") else "посчитан"
        again = ", повтор" if row.get("попытка") == 2 else ""
        return (f"{head} done ({mark}{again}) за {row['секунд']} с: {row['запрос']} — "
                f"документов {row.get('документов')}, включено {row.get('включено')}, "
                f"job {row.get('job_id')}{tail}")

    rows: list[dict] = []
    started = time.time()
    for i, text in enumerate(queries, 1):
        row = _attempt(stand, text, wait_s, force, openalex_max, deep)
        for _ in range(max(0, retries)):
            if row["итог"] == "done":
                break
            journal.say(report(i, row, tail=f"; повтор через {retry_pause_s:.0f} с"))
            time.sleep(retry_pause_s)
            retry = _attempt(stand, text, wait_s, force, openalex_max, deep)
            retry["попытка"] = 2
            retry["первая_попытка"] = {"итог": row["итог"],
                                       "ошибка": row.get("ошибка") or row.get("сообщение"),
                                       "секунд": row["секунд"]}
            row = retry
        rows.append(row)
        journal.say(report(i, row))
        if i < len(queries):
            time.sleep(pause_s)          # не занимаем обе дорожки пула подряд
    ok = sum(1 for r in rows if r["итог"] == "done")
    return {"начало": now(), "всего": len(queries), "успешно": ok,
            "секунд": round(time.time() - started, 1), "строки": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="https://signals.digital-projects.tech")
    ap.add_argument("--log", default="/srv/ws-data/warmup.log", help="файл лога прогрева")
    ap.add_argument("--summary", default="/srv/ws-data/warmup-last.json",
                    help="машинная сводка последнего прогона")
    ap.add_argument("--queries", help="файл с запросами, по одному в строке")
    ap.add_argument("--wait", type=float, default=1500.0,
                    help="предел ожидания области, с (должен быть больше WS_QUERY_TIMEOUT_S стенда)")
    ap.add_argument("--pause", type=float, default=5.0, help="пауза между областями, с")
    ap.add_argument("--retries", type=int, default=1,
                    help="сколько раз повторять неудачную область")
    ap.add_argument("--retry-pause", type=float, default=30.0,
                    help="пауза перед повтором неудачной области, с")
    ap.add_argument("--force", action="store_true",
                    help="считать заново, минуя дедупликацию (дороже: расходует токены)")
    ap.add_argument("--deep", action="store_true",
                    help="глубокий поиск: бюджеты ×2, до 20 минут на область (поле запроса deep)")
    ap.add_argument("--openalex-max", type=int, default=None,
                    help="потолок кредитов OpenAlex на каждый прогревочный запрос; "
                         "сервис его только понижает, поднять действующий нельзя")
    ap.add_argument("--only-between", type=parse_window, default=None, metavar="ЧЧ:ММ-ЧЧ:ММ",
                    help="начинать прогрев только в этом окне местного времени ВМ; "
                         "вне окна выйти без работы (код 0)")
    ap.add_argument("--require-ttl-min", type=int, default=None, metavar="МИНУТ",
                    help="не начинать прогрев, если окно дедупликации стенда "
                         "(/api/health → настройки.кэш_результата_мин) короче этого "
                         "числа минут: результат протухнет раньше, чем придёт жюри, "
                         "и кредиты уйдут впустую")
    args = ap.parse_args(argv)

    journal = Journal(args.log)
    if args.only_between is not None:
        local = datetime.now(timezone.utc).astimezone()
        minutes = local.hour * 60 + local.minute
        if not in_window(args.only_between, minutes):
            # Дневной прогрев занимает дорожку конвейера на полтора часа и
            # выбирает остаток суточного бюджета OpenAlex — ровно тогда, когда
            # стендом пользуется жюри (ревизия 2, п. 10). Это не ошибка
            # запуска, поэтому код 0: systemd не должен считать юнит упавшим.
            причина = (f"сейчас {local:%H:%M %z}, а окно прогрева "
                       f"{args.only_between[0] // 60:02d}:{args.only_between[0] % 60:02d}-"
                       f"{args.only_between[1] // 60:02d}:{args.only_between[1] % 60:02d} "
                       f"местного времени ВМ")
            journal.say(f"прогрев пропущен: {причина}")
            write_summary(args.summary, {"начало": now(), "итог": "пропущен",
                                         "причина": причина, "стенд": args.base_url}, journal)
            return 0
    queries = QUERIES
    if args.queries:
        queries = [q.strip() for q in Path(args.queries).read_text(encoding="utf-8").splitlines()
                   if q.strip()]

    stand = Stand(args.base_url, timeout=60.0)
    health = stand.health()
    if health.status != 200:
        journal.say(f"ПРОГРЕВ НЕ НАЧАТ: {args.base_url}/api/health отдал {health.status} "
                    f"({health.detail[:120]})")
        return 2
    if (health.data.get("llm") or {}).get("заглушка"):
        journal.say("ПРОГРЕВ НЕ НАЧАТ: на стенде включена заглушка WS_FAKE_QUERY — "
                    "прогревать нечего, конвейер не работает")
        return 2

    # Прогрев имеет смысл только если его результат доживёт до жюри. Окно
    # дедупликации стенда короче суток означает, что шесть посчитанных ночью
    # областей перестанут отдаваться ещё до обеда, и кредиты OpenAlex будут
    # потрачены впустую (ревизия 2, п. 1). Это же условие ловит и половинчатую
    # выкладку: WS_RESULT_TTL_MIN=1440 и понижение потолка `openalex_max` едут
    # на стенд ОДНОЙ выкладкой, поэтому короткий TTL значит, что API ещё старый
    # и просьбу о меньшем потолке молча игнорирует — то есть прогрев обойдётся
    # в полную цену, 6 × 1 500 кредитов. Проверка дешёвая: поле уже есть в
    # /api/health и у старой сборки.
    ttl = (health.data.get("настройки") or {}).get("кэш_результата_мин")
    if args.require_ttl_min:
        if not isinstance(ttl, int) or ttl < args.require_ttl_min:
            причина = (f"окно дедупликации стенда — {ttl!r} мин при требуемых "
                       f"{args.require_ttl_min}: результат прогрева протухнет раньше, чем "
                       f"придёт жюри. Прогрев не начат, чтобы не тратить кредиты OpenAlex "
                       f"впустую. Что делать: выложить код (deploy/deploy.sh) и проверить "
                       f"/api/health → настройки.кэш_результата_мин")
            journal.say(f"ПРОГРЕВ НЕ НАЧАТ: {причина}")
            write_summary(args.summary, {"начало": now(), "итог": "пропущен",
                                         "причина": причина, "стенд": args.base_url,
                                         "версия": health.data.get("версия")}, journal)
            return 0

    потолок = (f", потолок OpenAlex {args.openalex_max} кредитов на запрос"
               if args.openalex_max else "")
    journal.say(f"=== прогрев начат: {len(queries)} областей, стенд {args.base_url}, "
                f"версия {health.data.get('версия')}{потолок} ===")
    summary = warm(stand, queries, journal, wait_s=args.wait, force=args.force,
                   pause_s=args.pause, retries=args.retries,
                   retry_pause_s=args.retry_pause, openalex_max=args.openalex_max,
                   deep=args.deep)
    summary["стенд"] = args.base_url
    summary["потолок_openalex"] = args.openalex_max
    summary["версия"] = health.data.get("версия")
    summary["кэш_результата_мин"] = ttl
    summary["итог"] = "прогрет" if summary["успешно"] == summary["всего"] else "частично"
    journal.say(f"=== прогрев закончен: {summary['успешно']} из {summary['всего']} за "
                f"{summary['секунд']} с ===")
    write_summary(args.summary, summary, journal)
    return 0 if summary["успешно"] == summary["всего"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
