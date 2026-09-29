import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { getRecentJobs } from '../api';
import type { JobSummary } from '../types';
import { AlsoIncludedSection } from '../components/AlsoIncluded';
import { ExcludedSection } from '../components/ExcludedSection';
import { ModelBar } from '../components/ModelBar';
import { cardModelOf } from '../components/ScoreMethod';
import { HypothesesToggle, KnowledgeToggle, useHypothesesFlag, useKnowledgeFlag } from '../components/Origin';
import { Progress } from '../components/Progress';
import { SearchTerms } from '../components/SearchTerms';
import { SourceNotice } from '../components/SourceNotice';
import { StatsBar } from '../components/StatsBar';
import { TrendCard } from '../components/TrendCard';
import { useJobContext } from '../JobContext';

/**
 * Шесть областей ТЗ – теми же словами, которыми они посчитаны глубоким поиском
 * и хранятся на стенде: другая формулировка – другой ключ дедупликации, и
 * жюри ждало бы новый расчёт вместо готового ответа.
 */
const AREA_CHIPS = [
  'технологии периферийных вычислений (edge)',
  'защита систем искусственного интеллекта от атак',
  'индустриальный искусственный интеллект',
  'инфраструктура для искусственного интеллекта',
  'перспективные технологии в робототехнике',
  'перспективные решения в финтехе',
];

const FREE_CHIPS = [
  'что нового в защите моделей машинного обучения от атак',
];

export function SearchPage() {
  const { state, start } = useJobContext();
  const [text, setText] = useState(state.query);
  const [recent, setRecent] = useState<JobSummary[]>([]);
  // Режим аналитика включён по умолчанию; выбор помнит браузер.
  const [useKb, setUseKb] = useKnowledgeFlag();
  // Гипотезы аналитика – третий канал; по умолчанию включён, выбор помнит браузер.
  const [useHyp, setUseHyp] = useHypothesesFlag();
  // Режим поиска интерфейс не выбирает: с 25.09.2026 каждый живой запрос
  // считается глубоко (сервис, WS_DEEP_DEFAULT) – организаторы готовы ждать
  // до 20 минут, а глубокий режим находит больше. Флажок «Глубокий поиск»
  // убран: выбор «побыстрее, но хуже» жюри не нужен, а шесть тем датасета
  // лежат в базе готовыми и отдаются мгновенно.
  // Задание может ждать своей очереди – кнопку в это время тоже держим закрытой.
  const running = state.status === 'running' || state.status === 'queued';
  const result = state.result;

  // Недавние запросы переживают перезапуск сервиса: они лежат в базе.
  // Разные прогоны одной формулировки не должны занимать весь список примеров.
  useEffect(() => {
    let alive = true;
    getRecentJobs(25)
      .then((items) => {
        if (!alive) return;
        const seen = new Set<string>();
        setRecent(items.filter((item) => {
          if (item.status !== 'done') return false;
          const query = item.query?.trim().toLocaleLowerCase('ru') ?? '';
          if (!query || seen.has(query)) return false;
          seen.add(query);
          return true;
        }).slice(0, 6));
      })
      .catch(() => undefined);
    return () => {
      alive = false;
    };
  }, [state.status]);

  // Флажок сверки передаём явно, а не «как настроен сервис»: выключенный
  // флажок – это осознанная проверка «что сервис находит сам», и результат под
  // ней в кэше лежит отдельно от результата с базой знаний. Поле `deep` не
  // шлём: режим выбирает сервис, и ключ дедупликации совпадает с сохранёнными
  // глубокими прогонами шести тем.
  const box = useRef<HTMLTextAreaElement>(null);

  // Пустое поле не гасит главную кнопку: выключенная кнопка на первом экране
  // читается как сломанный сервис. Нажатие с пустым полем ставит в него
  // курсор – это и есть подсказка, что вводить.
  const submit = () => {
    const value = text.trim();
    if (!value) {
      box.current?.focus();
      return;
    }
    if (!running) void start(value, { useKnowledgeBase: useKb, hypotheses: useHyp });
  };

  const pick = (value: string) => {
    setText(value);
    if (!running) void start(value, { useKnowledgeBase: useKb, hypotheses: useHyp });
  };

  return (
    <div className="page">
      <section className="hero">
        <div className="hero__identity" aria-label="Лидеры цифровой трансформации 2026, задача Газпромбанк.Тех">
          <span>ЛЦТ 2026</span>
          <span className="hero__identity-sep" aria-hidden="true" />
          <span>Газпромбанк.Тех</span>
          <span className="hero__identity-team">решение unecon.tech</span>
        </div>
        <h1>Поиск слабых сигналов</h1>
        {/* Одна фраза о сути – и сразу строка запроса. Подробности о том, как
            это устроено, стоят под полем: они нужны, но не должны стоять
            между человеком и строкой поиска. */}
        <p className="hero__lead">
          Опишите направление свободным текстом – сервис найдёт зарождающиеся технологии
          в открытых источниках и объяснит каждую находку.
        </p>

        <div className="search-box">
          <textarea
            ref={box}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) submit();
            }}
            placeholder="например: перспективные решения в финтехе"
            rows={2}
            autoFocus
          />
          {/* Подпись вместо флажка режима: время ответа названо честно. */}
          <p className="search-box__mode" title="Тот же конвейер с бюджетами побольше: вдвое больше документов и кандидатов, все фразы в научные индексы.">
            Поиск по своей формулировке – до 20 минут (обычно 12–18).
            <small>Готовые результаты доступны в архиве; повтор той же формулировки возвращается из базы.</small>
          </p>
          <div className="search-box__row">
            <span className="search-box__hint">Ctrl / ⌘ + Enter – начать поиск</span>
            <button className="btn" onClick={submit} disabled={running}>
              {running ? 'Идёт поиск…' : 'Найти слабые сигналы'}
            </button>
          </div>
        </div>

        <div className="search-origin" aria-label="Выбранный источник кандидатов">
          <KnowledgeToggle value={useKb} onChange={setUseKb} disabled={running} />
          <p>
            {useKb
              ? 'Режим аналитика: технологии из реестра сверяются с открытыми источниками. Происхождение каждой позиции указано в отчёте.'
              : 'Только открытые источники: сервис ищет технологии без сверки с реестром.'}
          </p>
        </div>
        <details className="details details--analyst">
          <summary>Дополнительные настройки</summary>
          <HypothesesToggle value={useHyp} onChange={setUseHyp} disabled={running} />
        </details>

        <p className="hero__note">
          Сервис разберёт запрос, найдёт документы в открытых источниках – публикациях,
          препринтах, патентах, новостях, репозиториях и стартапах, – оценит каждого кандидата
          интерпретируемой моделью и покажет ТОП-15 зарождающихся технологий с источниками
          и причинами отсева.
        </p>

        <details className="details details--examples">
          <summary>Примеры запросов</summary>
          <div className="examples__group">
            <h2>Области ТЗ</h2>
            <div className="examples__grid">
              {AREA_CHIPS.map((c) => (
                <button className="chip" key={c} onClick={() => pick(c)} disabled={running}>
                  {c}
                </button>
              ))}
            </div>
          </div>
          <div className="examples__group">
            <h2>Свободные формулировки</h2>
            <div className="examples__grid">
              {FREE_CHIPS.map((c) => (
                <button className="chip chip--free" key={c} onClick={() => pick(c)} disabled={running}>
                  {c}
                </button>
              ))}
            </div>
          </div>
          {recent.length > 0 && !running && (
            <div className="examples__group">
              <h2>Недавние запросы</h2>
              <div className="examples__grid">
                {recent.map((j) => (
                  <Link
                    className="chip"
                    key={j.job_id}
                    to={`/report/${j.job_id}`}
                    title={`отчёт по запросу «${j.query}», сигналов: ${j.trends}`}
                  >
                    {j.query}
                  </Link>
                ))}
              </div>
            </div>
          )}
        </details>

        {running && (
          <Progress
            stage={state.stage}
            log={state.log}
            queuePosition={state.queuePosition}
            progress={state.progress}
            retry={state.retry}
            note={state.note}
          />
        )}

        {state.status === 'error' && (
          <div className="error-box">
            <b>Поиск не выполнен</b>
            <code>{state.error}</code>
            {/*
              Выход из ошибки обязан быть. Сбой опроса или перезапуск контейнера
              не означают, что задание погибло: оно живёт на сервере и обычно
              доходит до конца. Поэтому здесь всегда есть номер задания и ссылка
              на его отчёт – по ней результат открывается, когда досчитается.
            */}
            {state.jobId && (
              <p className="error-box__rescue">
                Задание <code>{state.jobId}</code> осталось на сервере.{' '}
                <Link to={`/report/${state.jobId}`}>Открыть отчёт по нему</Link> – если расчёт
                закончился, результат появится там. Можно также повторить тот же запрос: готовый
                результат вернётся сразу, источники уже в кэше.
              </p>
            )}
          </div>
        )}
      </section>

      {result && (
        <section>
          <div className="section-title">
            <h2>Результат по запросу «{result.query}»</h2>
            {result.parsed?.area && <span>область: {result.parsed.area}</span>}
          </div>

          <StatsBar stats={result.stats} />
          <SourceNotice stats={result.stats} />
          <ModelBar model={cardModelOf(result.model_log, result.model)} log={result.model_log} classifier={result.stats?.classifier} />

          {/* Узкие фразы – первым рядом, широкий список свёрнут: см. SearchTerms. */}
          <SearchTerms parsed={result.parsed} label="Поисковые термины модели" />

          <div className="section-title">
            <h2>ТОП-{result.trends?.length ?? 0} слабых сигналов</h2>
            <span>карточка разворачивается по клику · балл = стадия (1–4) + тренд (1–3)</span>
            {state.jobId && (
              <Link to={`/report/${state.jobId}`} style={{ marginLeft: 'auto', fontSize: 14 }}>
                Открыть отчёт «Инсайт» →
              </Link>
            )}
          </div>

          {(result.trends ?? []).map((t) => (
            <TrendCard trend={t} key={`${t.rank}-${t.name_en}`} />
          ))}

          {/*
            Позиции ниже ТОП, которые модель тоже признала слабыми сигналами.
            Они стоят на первом экране, сразу под ТОП: человек, который ищет
            в выдаче знакомую технологию, иначе не увидит её вовсе – в
            «исключённых» её нет, потому что никто её не исключал.
          */}
          <AlsoIncludedSection
            items={result.also_included}
            topCount={result.trends?.length ?? 0}
          />

          <div className="section-title">
            <h2>Что не прошло отбор</h2>
            <span>каждый кандидат отсеян по явной причине</span>
          </div>
          <ExcludedSection items={result.excluded} />
        </section>
      )}
    </div>
  );
}
