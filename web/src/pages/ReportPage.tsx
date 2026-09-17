import { useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { getJob } from '../api';
import { DocumentsTable } from '../components/DocumentsTable';
import { Predictors } from '../components/Predictors';
import { scoreHint } from '../components/TrendCard';
import { percent, ruDateTime, seconds } from '../format';
import { useJobContext } from '../JobContext';
import { loadLast } from '../session';
import type { QueryResult } from '../types';

const POLL_MS = 1500;

/**
 * Страница-отчёт «Инсайт»: документ по всему запросу.
 * Данные берём из состояния приложения, а при перезагрузке страницы
 * повторяем запрос GET /api/job/{id}.
 */
export function ReportPage() {
  const { jobId = '' } = useParams();
  const { state } = useJobContext();
  const saved = loadLast();

  const fromState = state.jobId === jobId && state.result ? state.result : null;
  const [result, setResult] = useState<QueryResult | null>(fromState);
  const [error, setError] = useState<string | null>(null);
  const [stage, setStage] = useState<string>('');
  const timer = useRef<number | null>(null);

  useEffect(() => {
    if (fromState) {
      setResult(fromState);
      return;
    }
    let alive = true;
    const tick = async () => {
      try {
        const job = await getJob(jobId, saved?.query ?? '');
        if (!alive) return;
        if (job.status === 'done' && job.result) setResult(job.result);
        else if (job.status === 'error') setError(job.error ?? 'неизвестная ошибка');
        else {
          setStage(job.stage ?? 'идёт поиск');
          timer.current = window.setTimeout(tick, POLL_MS);
        }
      } catch (e) {
        if (alive) setError((e as Error).message);
      }
    };
    void tick();
    return () => {
      alive = false;
      if (timer.current !== null) window.clearTimeout(timer.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobId]);

  if (error) {
    return (
      <div className="page page--narrow">
        <div className="error-box" style={{ marginTop: 30 }}>
          <b>Отчёт не собран</b>
          <code>{error}</code>
        </div>
        <p style={{ marginTop: 16 }}>
          <Link to="/">← вернуться к поиску</Link>
        </p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="page page--narrow">
        <p className="loading">Собираем отчёт… {stage && <>текущий шаг: {stage}</>}</p>
      </div>
    );
  }

  const stats = result.stats;
  const when = saved?.jobId === jobId ? saved.savedAt : Date.now();

  return (
    <div className="page page--narrow">
      <header className="report__head">
        <div className="report__kicker">Аналитический отчёт · слабые сигналы</div>
        <h1>{result.query}</h1>
        <div className="report__meta">
          <span>Дата: {ruDateTime(when)}</span>
          {result.parsed?.area && <span>Область: {result.parsed.area}</span>}
          <span>Модель: {result.model ?? '—'}</span>
          <span>Идентификатор запроса: {jobId}</span>
        </div>
      </header>

      <div className="report__actions no-print">
        <button className="btn btn--sm" onClick={() => window.print()}>
          Печать / PDF
        </button>
        <Link className="btn btn--ghost btn--sm" to="/">
          ← к поиску
        </Link>
      </div>

      <section className="report-section">
        <h2>Сводка</h2>
        <p style={{ marginTop: 8 }}>
          По запросу обработано <b>{fmt(stats?.documents)}</b>{' '}
          {plural(stats?.documents, 'документ', 'документа', 'документов')} из{' '}
          <b>{stats?.sources_used?.length ?? '—'}</b>{' '}
          {plural(stats?.sources_used?.length, 'источника', 'источников', 'источников')}. Из{' '}
          <b>{fmt(stats?.candidates)}</b> кандидатов в ТОП включено <b>{fmt(stats?.included)}</b>,
          исключено <b>{fmt(stats?.excluded)}</b>; с уверенностью выше 75 % —{' '}
          <b>{fmt(stats?.confident_75)}</b>. Общее время поиска — {seconds(stats?.seconds)}.
        </p>
        {stats?.sources_used && stats.sources_used.length > 0 && (
          <p className="muted" style={{ fontSize: 13 }}>
            Источники: {stats.sources_used.join(', ')}.
          </p>
        )}
        {result.parsed?.topic_ru && (
          <p className="muted" style={{ fontSize: 13 }}>
            Как разобран запрос: {result.parsed.topic_ru}
            {result.parsed.terms_en?.length ? ` · термины поиска: ${result.parsed.terms_en.join(', ')}` : ''}
          </p>
        )}
      </section>

      {(result.trends ?? []).map((t, i) => (
        <section className="report-section" key={`${t.rank}-${t.name_en}`}>
          <div className="report-section__head">
            <span className="report-section__num">{i + 1}.</span>
            <div>
              <h2>{t.name_ru}</h2>
              <div className="report-section__en">{t.name_en}</div>
            </div>
          </div>

          <div className="report-facts">
            <span className="pill">
              Балл: {t.score} / 7 — {scoreHint(t)}
            </span>
            <span className="pill">Вероятность слабого сигнала: {percent(t.probability)}</span>
            <span className="pill">Документов-подтверждений: {t.documents?.length ?? 0}</span>
          </div>

          {t.card?.description && (
            <div className="block">
              <h4>Описание</h4>
              <p>{t.card.description}</p>
            </div>
          )}
          {t.card?.advantage && (
            <div className="block">
              <h4>Потенциальное преимущество</h4>
              <p>{t.card.advantage}</p>
            </div>
          )}
          {t.card?.case && (
            <div className="block">
              <h4>Кейс</h4>
              <p>{t.card.case}</p>
            </div>
          )}
          {t.card?.explanation && (
            <div className="block block--why">
              <h4>Почему это слабый сигнал</h4>
              <p>{t.card.explanation}</p>
            </div>
          )}
          {t.card?.reports_assessment && (
            <div className="block">
              <h4>Оценки в аналитических отчётах</h4>
              <p>{t.card.reports_assessment}</p>
            </div>
          )}

          <div className="block">
            <h4>Ключевые предикторы</h4>
            <Predictors items={t.predictors} limit={8} />
          </div>

          <div className="block">
            <h4>Источники</h4>
            <DocumentsTable documents={t.documents} />
          </div>
        </section>
      ))}

      {result.excluded && result.excluded.length > 0 && (
        <section className="report-section">
          <h2>Исключённые кандидаты</h2>
          <p className="muted" style={{ fontSize: 13, marginTop: 6 }}>
            Кандидаты, проверенные сервисом и отсеянные с явной причиной.
          </p>
          <div className="table-wrap" style={{ marginTop: 10 }}>
            <table className="grid">
              <thead>
                <tr>
                  <th>Технология</th>
                  <th className="num">Вероятность</th>
                  <th className="num">Балл</th>
                  <th>Причина исключения</th>
                </tr>
              </thead>
              <tbody>
                {result.excluded.map((it, i) => (
                  <tr key={it.name_en + i}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{it.name_ru}</div>
                      <div className="card__name-en">{it.name_en}</div>
                    </td>
                    <td className="num">{percent(it.probability)}</td>
                    <td className="num">{it.score} / 7</td>
                    <td className="reason">{it.exclusion_reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

function fmt(v: number | undefined): string {
  return v === undefined || v === null ? '—' : v.toLocaleString('ru-RU');
}

function plural(n: number | undefined, one: string, few: string, many: string): string {
  if (n === undefined) return many;
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}
