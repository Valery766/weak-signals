import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { getRecentJobs } from '../api';
import { ruDateTimeIso, seconds } from '../format';
import type { JobSummary } from '../types';

/**
 * Архив отчётов: по умолчанию только готовые результаты.
 *
 * Зачем страница. Результаты лежат на сервере и открываются по постоянной
 * ссылке `/report/{job_id}`, но до 22.09.2026 попасть в них можно было только
 * через восемь чипсов «недавние запросы» на главной: всё, что старше, жюри не
 * видело вовсе, хотя оно никуда не девалось. Незавершённые и упавшие прогоны
 * остаются в архиве и доступны через фильтр, но не загромождают обычный список.
 *
 * Данные приходят готовыми строками `GET /api/jobs`; страница ничего не
 * досчитывает и обязана пережить любой пропуск полей – у старого задания нет
 * области, у незавершённого нет ни времени поиска, ни числа сигналов.
 */

/** Сколько строк просим за раз. Потолок `limit` на сервере – 25. */
const PAGE = 25;

/** Дальше сервер не пускает (`offset` ограничен 75), и это честно видно в подписи. */
const MAX_OFFSET = 75;

const STATUS_RU: Record<string, string> = {
  done: 'готов',
  running: 'идёт расчёт',
  queued: 'в очереди',
  error: 'ошибка',
};

/** Пометка статуса: цветом отличаем готовое от идущего и от упавшего. */
const STATUS_TONE: Record<string, string> = {
  done: ' pill--ok',
  running: ' pill--run',
  queued: ' pill--run',
  error: ' pill--bad',
};

export function ReportsPage() {
  const [rows, setRows] = useState<JobSummary[]>([]);
  const [filter, setFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState<'done' | 'all'>('done');
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [ready, setReady] = useState(false);
  const [more, setMore] = useState(false);

  const load = useCallback((offset: number) => {
    setLoading(true);
    getRecentJobs(PAGE, offset)
      .then((items) => {
        // Задания могли досчитаться между страницами, поэтому строки сводим по
        // номеру: одно задание в архиве должно быть одной строкой.
        setRows((prev) => merge(offset === 0 ? [] : prev, items));
        setMore(items.length >= PAGE && offset + PAGE <= MAX_OFFSET);
        setError(null);
      })
      .catch((e: Error) => setError(e.message))
      .finally(() => {
        setLoading(false);
        setReady(true);
      });
  }, []);

  useEffect(() => {
    load(0);
  }, [load]);

  // Порядок задаёт сервер, но архив всё равно сортирует сам: строки приходят
  // из двух мест (память сервиса и база), и порядок – это обещание страницы.
  const sorted = useMemo(
    () => [...rows].sort((a, b) => startedAt(b) - startedAt(a)),
    [rows],
  );

  const found = useMemo(() => {
    const needle = filter.trim().toLowerCase();
    return sorted.filter(
      (j) =>
        (statusFilter === 'all' || j.status === 'done') &&
        (!needle ||
          (j.query ?? '').toLowerCase().includes(needle) ||
          (j.area ?? '').toLowerCase().includes(needle)),
    );
  }, [sorted, filter, statusFilter]);

  const visibleCount = statusFilter === 'done'
    ? sorted.filter((j) => j.status === 'done').length
    : sorted.length;

  return (
    <div className="page">
      <section className="hero hero--tight">
        <h1>Архив отчётов</h1>
        <p className="hero__lead">
          Готовые отчёты: запрос, когда он был сделан, сколько занял поиск и сколько сигналов
          попало в ТОП. Отчёт открывается по постоянной ссылке и не протухает.
        </p>

        <div className="archive__tools">
          <input
            className="field"
            type="search"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="поиск по тексту запроса"
            aria-label="Поиск по тексту запроса"
          />
          <select
            className="field archive__status"
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value as 'done' | 'all')}
            aria-label="Статус отчётов"
          >
            <option value="done">Только готовые</option>
            <option value="all">Все статусы</option>
          </select>
          <span className="muted archive__count">
            {ready && !error && (
              <>
                {found.length === visibleCount
                  ? `${statusFilter === 'done' ? 'готовых' : 'прогонов'}: ${visibleCount}`
                  : `найдено ${found.length} из ${visibleCount}`}
              </>
            )}
          </span>
        </div>
      </section>

      {error && (
        <div className="error-box">
          <b>Не удалось получить список прогонов</b>
          <code>{error}</code>
          <p className="error-box__rescue">
            Сам архив ничего не считает – он только читает список заданий. Отчёт по известному
            номеру задания по-прежнему открывается по адресу <code>/report/&lt;номер&gt;</code>.
          </p>
        </div>
      )}

      {!error && ready && sorted.length === 0 && (
        <p className="empty">
          Прогонов пока нет. <Link to="/">Сделайте первый запрос</Link> – он появится здесь.
        </p>
      )}

      {found.length > 0 && (
        <div className="table-wrap">
          <table className="grid grid--archive">
            <thead>
              <tr>
                <th>Дата и время</th>
                <th>Запрос</th>
                <th>Область</th>
                <th>Статус</th>
                <th className="num">Сигналов в ТОП</th>
                <th className="num">Время поиска</th>
                <th>Отчёт</th>
              </tr>
            </thead>
            <tbody>
              {found.map((j) => (
                <tr key={j.job_id}>
                  <td className="archive__when">{ruDateTimeIso(j.created_at ?? j.finished_at)}</td>
                  <td>
                    <span className="archive__query">{j.query?.trim() || '–'}</span>
                    {j.status === 'error' && j.error && (
                      <span className="archive__error">{j.error}</span>
                    )}
                  </td>
                  <td>{j.area?.trim() || '–'}</td>
                  <td>
                    <span className={'pill' + (STATUS_TONE[j.status ?? ''] ?? '')}>
                      {STATUS_RU[j.status ?? ''] ?? j.status ?? '–'}
                    </span>
                  </td>
                  <td className="num">{j.status === 'done' ? (j.trends ?? '–') : '–'}</td>
                  <td className="num">
                    {typeof j.seconds === 'number' ? seconds(j.seconds) : '–'}
                  </td>
                  <td>
                    <Link to={`/report/${j.job_id}`}>открыть</Link>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {ready && found.length === 0 && sorted.length > 0 && (
        <p className="empty">
          {filter.trim()
            ? `По запросу «${filter.trim()}» среди выбранных отчётов ничего не нашлось.`
            : 'Готовых отчётов среди загруженных заданий пока нет. Другие статусы доступны через фильтр.'}
        </p>
      )}

      <div className="archive__foot">
        {loading && <span className="muted">Загружаем список…</span>}
        {!loading && more && (
          <button className="btn btn--ghost btn--sm" onClick={() => load(rows.length)}>
            Показать ещё
          </button>
        )}
        {!loading && !more && sorted.length > 0 && (
          <span className="muted">
            Загружены последние {sorted.length}{' '}
            {plural(sorted.length, 'прогон', 'прогона', 'прогонов')}
            {sorted.length > MAX_OFFSET && ' – дальше архив не листается'}.
          </span>
        )}
      </div>
    </div>
  );
}

/** Строки двух страниц в одну, без повторов: одно задание – одна строка. */
function merge(prev: JobSummary[], next: JobSummary[]): JobSummary[] {
  const byId = new Map(prev.map((j) => [j.job_id, j]));
  for (const j of next) byId.set(j.job_id, j);
  return [...byId.values()];
}

/** Когда задание начато; нет отметки – в конец списка, а не в начало. */
function startedAt(j: JobSummary): number {
  const ms = Date.parse(j.created_at ?? j.finished_at ?? '');
  return Number.isNaN(ms) ? 0 : ms;
}

function plural(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}
