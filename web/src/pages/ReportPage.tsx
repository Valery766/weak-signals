import { useEffect, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { getJob } from '../api';
import { SourceNotice } from '../components/SourceNotice';
import { ALSO_NOTE, AlsoIncludedTable, alsoHeading, alsoRows } from '../components/AlsoIncluded';
import { CardBlocks, CardWarningsBlock, SignalFacts } from '../components/CardBlocks';
import { DocumentsTable } from '../components/DocumentsTable';
import { ExcludedTable } from '../components/ExcludedTable';
import { HYP_NOTE, HypothesisBlock, KB_NOTE, KnowledgeBlock, OriginBadge, hypothesesSummary, knowledgeSummary } from '../components/Origin';
import { Predictors } from '../components/Predictors';
import { PrintFooter, PrintSheet } from '../components/PrintFooter';
import { ReportTopTable } from '../components/ReportTopTable';
import { modelsUsed, ScoreMethod, cardModelOf } from '../components/ScoreMethod';
import { SearchTerms } from '../components/SearchTerms';
import { REPORT_SIGNATURE, SERVICE_HOST, SERVICE_URL, TEAM } from '../config';
import { ruDateTime, ruNumber, seconds } from '../format';
import { useJobContext } from '../JobContext';
import { loadLast } from '../session';
import type { QueryResult } from '../types';

import { BACKGROUND_MAX_MS, MAX_POLL_FAILS, RETRY_MS } from '../useJob';

const POLL_MS = 1500;

/**
 * Страница-отчёт «Инсайт»: документ по всему запросу.
 *
 * ТЗ требует, чтобы страница-инсайт читалась как деловой отчёт и печаталась в
 * PDF, поэтому она построена по структуре документа: титульная шапка с
 * реквизитами запроса, сводка со счётчиками, таблица ТОП, разделы по каждому
 * сигналу, перечень исключённых кандидатов и методический раздел «как
 * считалась оценка». Всё, что есть в отчёте, приходит из ответа сервиса –
 * страница ничего не досочиняет и ничего не прячет.
 *
 * Данные берём из состояния приложения, а при перезагрузке страницы
 * повторяем запрос GET /api/job/{id}: ссылка на отчёт должна открываться
 * у жюри в чистом браузере.
 */
export function ReportPage() {
  const { jobId = '' } = useParams();
  const { state } = useJobContext();
  const saved = loadLast();

  const fromState = state.jobId === jobId && state.result ? state.result : null;
  const [result, setResult] = useState<QueryResult | null>(fromState);
  const [finishedAt, setFinishedAt] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stage, setStage] = useState<string>('');
  const [note, setNote] = useState<string | null>(null);
  const timer = useRef<number | null>(null);

  // Эта страница – последняя надежда жюри: ссылка на неё стоит и в блоке
  // ошибки поиска, и в «недавних запросах». Поэтому опрос здесь такой же
  // упрямый, как в useJob: единичный 502 от nginx или перезапуск контейнера
  // не имеют права превращать живое задание в «Отчёт не собран».
  useEffect(() => {
    if (fromState) {
      setResult(fromState);
      return;
    }
    let alive = true;
    let fails = 0;
    let backgroundSince: number | null = null;
    const tick = async () => {
      try {
        const job = await getJob(jobId, saved?.query ?? '');
        if (!alive) return;
        fails = 0;
        if (job.status === 'done' && job.result) {
          setResult(job.result);
          setFinishedAt(job.finished_at ?? job.created_at ?? null);
          return;
        }
        if (job.status === 'error') {
          // Предел времени вышел, а расчёт идёт: ждём его, а не показываем ошибку.
          const keeps =
            job['продолжается_в_фоне'] ||
            (typeof job.error === 'string' && job.error.includes('Расчёт продолжается'));
          if (keeps) {
            const since = backgroundSince ?? Date.now();
            backgroundSince = since;
            if (Date.now() - since < BACKGROUND_MAX_MS) {
              setStage(job.stage ?? 'идёт поиск');
              setNote('отведённое время вышло, но расчёт продолжается – ждём результат');
              timer.current = window.setTimeout(tick, POLL_MS * 2);
              return;
            }
          }
          setError(job.error ?? 'неизвестная ошибка');
          return;
        }
        setStage(job.stage ?? 'идёт поиск');
        setNote(null);
        timer.current = window.setTimeout(tick, POLL_MS);
      } catch (e) {
        if (!alive) return;
        fails += 1;
        if (fails >= MAX_POLL_FAILS) {
          setError(`не удалось получить отчёт (${fails} попыток подряд): ${(e as Error).message}`);
          return;
        }
        setNote(`стенд не ответил (${(e as Error).message}); повторяем, попытка ${fails}`);
        timer.current = window.setTimeout(tick, RETRY_MS);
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
          <p className="error-box__rescue">
            Задание <code>{jobId}</code>. Если расчёт ещё идёт, страницу можно обновить через
            несколько минут – результат сохраняется на сервере и открывается по этой же ссылке.
          </p>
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
        {note && <p className="progress__note progress__note--wait">{note}</p>}
      </div>
    );
  }

  const stats = result.stats;
  const trends = result.trends ?? [];
  const excluded = result.excluded ?? [];
  // Позиции ниже ТОП: поля может не быть – отчёты прогонов до 21.09.2026 его не
  // содержат, и тогда раздел просто не печатается.
  const also = alsoRows(result.also_included, trends.length);
  const when = reportDate(finishedAt, saved?.jobId === jobId ? saved.savedAt : null);
  const whenText = ruDateTime(when);
  const models = modelsUsed(result.model_log);
  const cardModel = cardModelOf(result.model_log, result.model);

  // Тело документа отдельно от обёртки: при печати оно лежит внутри листа
  // с повторяющимся колонтитулом (см. PrintSheet), на экране – просто блоки.
  const body = (
    <>
      {/* ------------------------------ шапка ------------------------------ */}
      <header className="report__head">
        <div className="report__kicker">
          Аналитический отчёт · слабые сигналы · {TEAM}
        </div>
        <h1>{result.query}</h1>
        <p className="report__lead">
          Отчёт сформирован сервисом «Слабые сигналы» по открытым источникам в момент запроса.
          Каждое утверждение опирается на документ из таблицы источников; тексты на русском,
          переводы помечены «автоперевод», оригинальные название, ссылка, дата и язык сохранены.
        </p>

        <dl className="report__meta">
          <Meta term="Дата формирования" value={whenText} />
          <Meta term="Номер задания" value={jobId} mono />
          {result.parsed?.area && <Meta term="Область" value={result.parsed.area} />}
          <Meta term="Модель карточек" value={cardModel} />
          <Meta
            term="Модели в работе"
            value={models.length > 0 ? models.map((m) => m.model).join(' · ') : 'вызовов не было'}
          />
          <Meta
            term="Классификатор"
            value={
              stats?.classifier?.name
                ? `${stats.classifier.name}${
                    stats.classifier.threshold !== undefined
                      ? `, порог ${ruNumber(stats.classifier.threshold)}`
                      : ''
                  }${stats.classifier.fallback ? ' (откат: рабочей модели не было)' : ''}`
                : 'не указан'
            }
          />
          <Meta term="Время поиска" value={seconds(stats?.seconds)} />
          {/* Адаптивная глубина: если стенд считал второй глубокий запрос рядом,
              бюджеты этого прогона ×1 – жюри должно видеть это и причину. */}
          {stats?.глубокий_поиск && (
            <Meta
              term="Режим поиска"
              value={
                stats.глубина_снижена
                  ? `глубокий, бюджеты ×${stats.глубина ?? 1} – ${stats.глубина_снижена}`
                  : `глубокий: бюджеты ×${stats.глубина ?? 2}, все фразы в научные индексы`
              }
            />
          )}
          <Meta term="Адрес отчёта" value={`${SERVICE_HOST}/report/${jobId}`} mono />
        </dl>
      </header>

      <div className="report__actions no-print">
        <button className="btn btn--sm" onClick={() => window.print()}>
          Печать / PDF
        </button>
        <Link className="btn btn--ghost btn--sm" to="/">
          ← к поиску
        </Link>
        <span className="report__hint">
          В диалоге печати выберите «Сохранить как PDF», поля – по умолчанию, фон включать не нужно.
        </span>
      </div>

      {/* ------------------------------ сводка ----------------------------- */}
      <section className="report-section">
        <h2>Сводка запроса</h2>
        <div className="report__counters">
          <Counter value={fmt(stats?.documents)} label="документов обработано" />
          <Counter value={String(stats?.sources_used?.length ?? '–')} label="источников" />
          <Counter value={fmt(stats?.candidates)} label="кандидатов" />
          <Counter value={fmt(stats?.included)} label="признано сигналами" accent />
          <Counter value={fmt(stats?.excluded)} label="исключено с причиной" />
          <Counter value={fmt(stats?.confident_75)} label="с уверенностью > 75 %" />
          <Counter value={seconds(stats?.seconds)} label="время поиска" />
        </div>

        <p className="report__summary">
          По запросу обработано <b>{fmt(stats?.documents)}</b>{' '}
          {plural(stats?.documents, 'документ', 'документа', 'документов')} из{' '}
          <b>{stats?.sources_used?.length ?? '–'}</b>{' '}
          {plural(stats?.sources_used?.length, 'источника', 'источников', 'источников')}. Из{' '}
          <b>{fmt(stats?.candidates)}</b> кандидатов правила отбора пропустили{' '}
          <b>{fmt(stats?.included)}</b>, исключено с причиной <b>{fmt(stats?.excluded)}</b>;
          с уверенностью выше 75 % – <b>{fmt(stats?.confident_75)}</b>. Карточки написаны для
          ТОП-{trends.length}
          {also.length > 0 && (
            <>
              , ещё <b>{also.length}</b>{' '}
              {plural(also.length, 'позиция названа', 'позиции названы', 'позиций названо')} ниже
              ТОП – с вероятностью, стадией, трендом и ссылками, но без карточки
            </>
          )}
          .
        </p>

        {/* База знаний методологов: что из разметки темы подтвердил живой поиск. */}
        {knowledgeSummary(stats?.knowledge_base) && (
          <p className="report__summary report__kb">
            <b>База знаний методологов:</b> {knowledgeSummary(stats?.knowledge_base)}
            {stats?.knowledge_base?.in_top !== undefined && (
              <>
                {' '}– в ТОП <b>{stats.knowledge_base.in_top}</b>, ниже ТОП{' '}
                <b>{stats.knowledge_base.below_top ?? 0}</b>, не подтверждено живым поиском{' '}
                <b>{stats.knowledge_base.not_confirmed ?? 0}</b> (названы среди исключённых)
              </>
            )}
            . {KB_NOTE} Позиции из базы знаний помечены в таблицах и разделах ниже.
          </p>
        )}

        {/* Гипотезы аналитика: что из названного моделью подтвердил документами живой поиск. */}
        {hypothesesSummary(stats?.hypotheses) && (
          <p className="report__summary report__hyp">
            <b>Гипотезы аналитика:</b> {hypothesesSummary(stats?.hypotheses)}
            {stats?.hypotheses?.in_top !== undefined && (
              <>
                {' '}– в ТОП <b>{stats.hypotheses.in_top}</b>, ниже ТОП{' '}
                <b>{stats.hypotheses.below_top ?? 0}</b>, совпали с находками живого поиска{' '}
                <b>{stats.hypotheses.merged ?? 0}</b>, не подтверждено документами{' '}
                <b>{stats.hypotheses.not_confirmed ?? 0}</b>, снято фильтром и правилами{' '}
                <b>{(stats.hypotheses.filtered ?? 0) + (stats.hypotheses.rejected ?? 0)}</b>
                {(stats.hypotheses.cut_by_deadline ?? 0) > 0 && (
                  <>
                    , не проверено по времени <b>{stats.hypotheses.cut_by_deadline}</b>
                  </>
                )}
              </>
            )}
            . {HYP_NOTE} Позиции из гипотез помечены в таблицах и разделах ниже.
          </p>
        )}

        <SourceNotice stats={stats} />

        <dl className="report__meta report__meta--wide">
          {stats?.sources_used && stats.sources_used.length > 0 && (
            <Meta term="Источники" value={stats.sources_used.join(', ')} />
          )}
          {result.parsed?.topic_ru && <Meta term="Как разобран запрос" value={result.parsed.topic_ru} />}
        </dl>

        {/* Поисковые фразы – отдельным блоком, а не строкой реквизитов: узких
            фраз до десятка, широких бывает под сорок, и в одну строку через
            «·» они читаются как сплошной текст. */}
        <SearchTerms parsed={result.parsed} />
      </section>

      {/* ------------------------------ ТОП -------------------------------- */}
      <section className="report-section">
        <h2>ТОП-{trends.length} слабых сигналов</h2>
        <p className="report-section__lead">
          Балл = стадия (1–4) + тренд (1–3). Порядок задан рангом: вероятность, балл и разнообразие
          подтверждений. Подробности по каждому сигналу – в разделах ниже.
        </p>
        <ReportTopTable trends={trends} />
      </section>

      {/* --------------------------- сигналы ------------------------------- */}
      {trends.map((t, i) => (
        <section className="report-section report-signal" id={`signal-${i + 1}`} key={`${t.rank}-${t.name_en}`}>
          <div className="report-signal__top">
            <div className="report-section__head">
              <span className="report-section__num">{i + 1}.</span>
              <div>
                <h2>
                  {t.name_ru}
                  <OriginBadge row={t} />
                </h2>
                <div className="report-section__en">{t.name_en}</div>
              </div>
            </div>
            <SignalFacts trend={t} />
          </div>

          {/* Текст карточки – тот же компонент, что и на странице поиска. */}
          <CardBlocks trend={t} />
          <CardWarningsBlock trend={t} />
          <KnowledgeBlock
            kb={t.knowledge_base}
            probabilityKind={t.probability_kind}
            featuresSource={t.features_source}
          />
          <HypothesisBlock hyp={t.hypothesis} />

          <div className="block">
            <h4>Ключевые предикторы</h4>
            <Predictors items={t.predictors} limit={8} />
          </div>

          <div className="block block--docs">
            <h4>Источники</h4>
            <DocumentsTable documents={t.documents} />
          </div>
        </section>
      ))}

      {/* ------------------- также признаны сигналами ---------------------- */}
      {also.length > 0 && (
        <section className="report-section">
          <h2>{alsoHeading(also)}</h2>
          <p className="report-section__lead">{ALSO_NOTE}</p>
          <AlsoIncludedTable rows={also} />
        </section>
      )}

      {/* -------------------------- исключённые ---------------------------- */}
      <section className="report-section">
        <h2>Исключённые кандидаты</h2>
        <p className="report-section__lead">
          Кандидаты, которых сервис проверил и отсеял. Зрелые технологии, стандарты, хайп и шум
          выводятся из ТОП с явной причиной – это требование ТЗ, а не умолчание интерфейса.
        </p>
        {excluded.length > 0 ? (
          <ExcludedTable items={excluded} />
        ) : (
          <p className="muted">По этому запросу ни один кандидат не был отсеян.</p>
        )}
      </section>

      {/* ------------------------ методический блок ------------------------ */}
      <section className="report-section">
        <h2>Как считалась оценка</h2>
        <p className="report-section__lead">
          Раздел объясняет каждое число отчёта: откуда берётся балл, что означает вероятность,
          как строится порядок в ТОП, чем отличаются уровни доверия источников и по каким правилам
          кандидаты выбывают.
        </p>
        <ScoreMethod result={result} />
      </section>

      {/* ------------------------- выходные данные ------------------------- */}
      <footer className="report__colophon">
        <p>
          {REPORT_SIGNATURE}. Отчёт сформирован {whenText}, задание № {jobId}.
        </p>
        <p className="muted">
          Постоянный адрес отчёта: {SERVICE_URL}/report/{jobId}
        </p>
      </footer>
    </>
  );

  return (
    <div className="page page--narrow report">
      <PrintSheet footer={<PrintFooter jobId={jobId} date={whenText} />}>{body}</PrintSheet>
    </div>
  );
}

/** Строка реквизитов: подпись и значение. В печати идёт в две колонки. */
function Meta({ term, value, mono = false }: { term: string; value: string; mono?: boolean }) {
  return (
    <div className="report__meta-item">
      <dt>{term}</dt>
      <dd className={mono ? 'mono' : undefined}>{value}</dd>
    </div>
  );
}

/** Счётчик шапки: крупное число и подпись. */
function Counter({ value, label, accent = false }: { value: string; label: string; accent?: boolean }) {
  return (
    <div className={'report__counter' + (accent ? ' report__counter--accent' : '')}>
      <b>{value}</b>
      <span>{label}</span>
    </div>
  );
}

/**
 * Дата отчёта. Сначала – когда сервис закончил задание (это дата документа),
 * потом – когда результат сохранён в сессии, и только затем текущее время.
 */
function reportDate(finishedAt: string | null, savedAt: number | null): number {
  if (finishedAt) {
    const ms = Date.parse(finishedAt);
    if (!Number.isNaN(ms)) return ms;
  }
  return savedAt ?? Date.now();
}

function fmt(v: number | undefined): string {
  return v === undefined || v === null ? '–' : v.toLocaleString('ru-RU');
}

function plural(n: number | undefined, one: string, few: string, many: string): string {
  if (n === undefined) return many;
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}
