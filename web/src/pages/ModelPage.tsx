import { useEffect, useState, type ReactNode } from 'react';
import { getModel } from '../api';
import { Markdown } from '../components/Markdown';
import { percent, ruNumber } from '../format';
import { displayText } from '../typography';
import type { Coefficient, ModelCard, ModelInfo } from '../types';

/**
 * Страница «Модель»: показывает то, что реально отдаёт `GET /api/model` –
 * рабочую модель и её роль, файл и вариант обучения, порог, число признаков,
 * честные метрики, команду воспроизведения и вариант для сравнения, если он
 * есть. В коде страницы нет ни одного зашитого числа, имени модели или файла:
 * всё читается из ответа, а незнакомые поля паспорта показываются как есть.
 */
export function ModelPage() {
  const [data, setData] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    getModel()
      .then((d) => alive && setData(d))
      .catch((e: Error) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, []);

  if (error) {
    return (
      <div className="page page--narrow">
        <div className="error-box" style={{ marginTop: 30 }}>
          <b>Не удалось получить описание модели</b>
          <code>{error}</code>
        </div>
      </div>
    );
  }
  if (!data) return <div className="page page--narrow"><p className="loading">Загружаем модель…</p></div>;

  const cards = Object.entries(data.models ?? {});
  const working = pickWorking(data, cards);
  const others = cards.filter(([key]) => key !== working?.[0]);
  const warnings = data.warnings ?? [];
  const main = working?.[1];
  // Коэффициенты верхнего уровня – рабочей модели. Если порог паспорта с ними
  // не сходится, честно об этом говорим, а не показываем чужие числа молча.
  const thresholdMismatch =
    main?.threshold !== undefined && main.threshold !== null && data.threshold !== undefined
      ? Math.abs(main.threshold - data.threshold) > 0.005
      : false;

  return (
    <div className="page page--narrow">
      <section className="hero">
        <h1>Модель</h1>
        <p className="hero__lead">
          Логистическая регрессия на стандартизованных признаках открытых источников. Вклад признака
          в конкретный вердикт равен коэффициенту, умноженному на стандартизованное значение, – поэтому
          объяснение в карточке сигнала точное, а не приближённое. Ниже – паспорт модели, который
          сервис отдаёт по <code>GET /api/model</code>: чем считается запрос прямо сейчас.
        </p>

        {warnings.length > 0 && (
          <div className="warn-box">
            <b>Предупреждения сервиса о моделях</b>
            <ul>
              {warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          </div>
        )}

        <div className="modelbar">
          <div className="modelbar__head">
            <span>
              Рабочая модель: <b>{main?.name ?? 'не указана'}</b>
            </span>
            {main?.role && (
              <>
                <span className="modelbar__sep">·</span>
                <span className="muted">{main.role}</span>
              </>
            )}
          </div>
          <div className="modelbar__head" style={{ marginTop: 6 }}>
            <span>
              Порог решения: <b>{ruNumber(data.threshold)}</b>
              {data.threshold !== undefined && <> ({percent(data.threshold, 0)})</>}
            </span>
            <span className="modelbar__sep">·</span>
            <span className="muted">кандидат считается слабым сигналом, если вероятность выше порога</span>
            {main?.n_features ? (
              <>
                <span className="modelbar__sep">·</span>
                <span className="muted">признаков: {main.n_features}</span>
              </>
            ) : null}
          </div>
          {data.query_model && (
            <div className="modelbar__head" style={{ marginTop: 6 }}>
              <span className="muted">
                Кандидатов запроса классифицирует: <b>{data.query_model}</b>
              </span>
            </div>
          )}
          {thresholdMismatch && (
            <p className="muted" style={{ fontSize: 12.5, marginTop: 8 }}>
              Порог в паспорте модели – {ruNumber(main?.threshold)}: он отличается от порога верхнего
              уровня ответа. Коэффициенты ниже относятся к порогу {ruNumber(data.threshold)}.
            </p>
          )}
        </div>

        {data.classify_rule && (
          <p className="muted" style={{ fontSize: 13, marginTop: 12 }}>
            Правило маршрутизации проверки названий: {data.classify_rule}
          </p>
        )}
        {data.stage2_rule && (
          <p className="muted" style={{ fontSize: 13, marginTop: 8 }}>
            Как повторить вероятность из ТОП: {data.stage2_rule}
          </p>
        )}
      </section>

      {main && (
        <>
          <div className="section-title">
            <h2>Паспорт рабочей модели</h2>
            <span>{main.file ?? ''}</span>
          </div>
          <Passport card={main} />
          <Metrics metrics={main.metrics} title="Метрики" />
          <Checks checks={main.checks} />
        </>
      )}

      <div className="section-title">
        <h2>Коэффициенты</h2>
        <span>
          {data.coefficients.length}
          {main?.n_features ? ` из ${main.n_features}` : ''} признаков, по убыванию влияния
        </span>
      </div>
      <CoefTable items={data.coefficients} />
      <p className="pred__legend">
        Синий коэффициент повышает вероятность отнесения к слабым сигналам, красный – понижает.
      </p>

      {others.map(([key, card]) => (
        <section key={key}>
          <div className="section-title">
            <h2>Вариант для сравнения</h2>
            <span>{card.name ?? key}</span>
          </div>
          <p className="muted" style={{ fontSize: 13, marginTop: -4 }}>
            {card.role ?? 'вторая обученная модель сервиса'}
          </p>
          <Passport card={card} />
          <Metrics metrics={card.metrics} title="Метрики варианта" />
          <Checks checks={card.checks} />
          {card.coefficients && card.coefficients.length > 0 && (
            <details className="details">
              <summary>Сильнейшие коэффициенты варианта – {card.coefficients.length}</summary>
              <CoefTable items={card.coefficients} />
            </details>
          )}
        </section>
      ))}

      {data.report_md && (
        <>
          <div className="section-title">
            <h2>Отчёт о качестве</h2>
            <span>{main?.report ?? ''}</span>
          </div>
          <Markdown text={data.report_md} />
        </>
      )}
    </div>
  );
}

/** Какая модель рабочая: та, что классифицирует запросы, иначе – по роли. */
function pickWorking(
  data: ModelInfo,
  cards: Array<[string, ModelCard]>,
): [string, ModelCard] | undefined {
  if (cards.length === 0) return undefined;
  // query_model может прийти как «stage1 (откат)» – берём сам ключ.
  const queryKey = (data.query_model ?? '').split(' ')[0].trim();
  return (
    cards.find(([key]) => key === queryKey) ??
    cards.find(([, card]) => (card.role ?? '').trim().startsWith('рабочая')) ??
    cards.find(([, card]) => card['загружена']) ??
    cards[0]
  );
}

/** Поля паспорта, у которых на странице своя строка; остальные покажем как есть. */
const PASSPORT_KEYS = [
  'key', 'name', 'role', 'file', 'features', 'variant', 'actual_variant', 'terms_style',
  'used_for', 'report', 'train_cmd', 'live_terms', 'checks', 'metrics', 'coefficients',
  'threshold', 'n_features', 'файл_есть', 'загружена',
];

function Passport({ card }: { card: ModelCard }) {
  const rows: Array<[string, ReactNode]> = [
    ['Роль', card.role],
    ['Файл модели', card.file ? <FileState card={card} /> : null],
    ['Вариант обучения', <VariantState card={card} key="variant" />],
    ['Порог решения', card.threshold === undefined || card.threshold === null
      ? null
      : `${ruNumber(card.threshold)} (${percent(card.threshold, 0)})`],
    ['Признаков', card.n_features ?? null],
    ['Где используется', card.used_for],
    ['Стиль терминов', card.terms_style ? displayText(card.terms_style) : card.terms_style],
    ['Признаки обучающей выборки', card.features ? <code>{card.features}</code> : null],
    ['Команда обучения', card.train_cmd ? <code>{card.train_cmd}</code> : null],
    ['Отчёт', card.report ? <code>{card.report}</code> : null],
    ['Проверка на живых терминах', card.live_terms],
  ];
  // Поле, которого страница не знает (бэкенд добавил новое), не теряем.
  for (const [key, value] of Object.entries(card)) {
    if (PASSPORT_KEYS.includes(key)) continue;
    if (value === null || value === undefined || typeof value === 'object') continue;
    rows.push([ruLabel(key), fmtValue(value)]);
  }
  return <Facts rows={rows} />;
}

function FileState({ card }: { card: ModelCard }) {
  const exists = card['файл_есть'];
  const loaded = card['загружена'];
  return (
    <>
      <code>{card.file}</code>
      {exists === false && <span className="tag-bad">файла нет</span>}
      {exists !== false && loaded === false && <span className="tag-bad">не загружена</span>}
      {loaded === true && <span className="tag-ok">загружена</span>}
    </>
  );
}

/** Вариант из паспорта против того, что реально лежит в файле (по отпечатку). */
function VariantState({ card }: { card: ModelCard }) {
  const { variant, actual_variant: actual } = card;
  if (!variant && !actual) return null;
  if (actual && variant && actual === variant) {
    return (
      <>
        {variant} <span className="tag-ok">отпечаток коэффициентов совпал</span>
      </>
    );
  }
  if (actual) {
    return (
      <>
        {variant ?? '–'} <span className="tag-bad">в файле «{actual}» – отпечаток не совпал</span>
      </>
    );
  }
  return (
    <>
      {variant} <span className="tag-bad">отпечаток файла незнакомый: метрики могут быть не от него</span>
    </>
  );
}

/** Метрики паспорта: скаляры строками, группы (CV, LOAO) – списком значений. */
function Metrics({ metrics, title }: { metrics?: Record<string, unknown>; title: string }) {
  if (!metrics || Object.keys(metrics).length === 0) return null;
  const hints: Record<string, string> = {};
  const rows: Array<[string, unknown]> = [];
  for (const [key, value] of Object.entries(metrics)) {
    if (value === null || value === undefined || value === '') continue;
    if (key.endsWith('_пояснение')) {
      hints[key.slice(0, -'_пояснение'.length)] = String(value);
      continue;
    }
    rows.push([key, value]);
  }
  if (rows.length === 0) return null;

  return (
    <>
      <div className="section-title">
        <h2>{title}</h2>
        <span>из файла метрик рядом с моделью</span>
      </div>
      <Facts
        rows={rows.map(([key, value]) => [
          ruLabel(key),
          <span key={key}>
            {typeof value === 'object' ? (
              <span className="kv">
                {Object.entries(value as Record<string, unknown>).map(([k, v]) => (
                  <span className="pill" key={k}>
                    {ruLabel(k)} {fmtValue(v)}
                  </span>
                ))}
              </span>
            ) : (
              fmtValue(value)
            )}
            {hints[key] && <span className="facts__hint">{displayText(hints[key])}</span>}
          </span>,
        ])}
      />
    </>
  );
}

/** Проверки, которые нельзя пересчитать без сети: показываем как есть. */
function Checks({ checks }: { checks?: Record<string, string | number | null> }) {
  const rows = Object.entries(checks ?? {}).filter(([, v]) => v !== null && v !== undefined && v !== '');
  if (rows.length === 0) return null;
  return (
    <>
      <div className="section-title">
        <h2>Проверки</h2>
        <span>замеры, которые нельзя пересчитать без сети</span>
      </div>
      <Facts rows={rows.map(([key, value]) => [ruLabel(key), fmtValue(value)])} />
    </>
  );
}

function CoefTable({ items }: { items: Coefficient[] }) {
  const max = Math.max(...items.map((c) => Math.abs(c.coef)), 0.01);
  return (
    <div className="table-wrap">
      <table className="grid">
        <thead>
          <tr>
            <th>Признак</th>
            <th>Что он означает</th>
            <th className="num">Коэффициент</th>
            <th>Направление</th>
          </tr>
        </thead>
        <tbody>
          {items.map((c) => {
            const positive = c.coef >= 0;
            const width = `${(Math.abs(c.coef) / max) * 50}%`;
            return (
              <tr key={c.feature}>
                <td style={{ fontFamily: 'var(--mono)', fontSize: 12.5 }}>{c.feature}</td>
                <td>{c.ru ?? '–'}</td>
                <td className="num" style={{ color: positive ? 'var(--accent)' : 'var(--neg)' }}>
                  {positive ? '+' : '−'}
                  {Math.abs(c.coef).toFixed(2)}
                </td>
                <td>
                  <div className="coef-bar">
                    <i className={`pred__bar pred__bar--${positive ? 'pos' : 'neg'}`} style={{ width }} />
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** Таблица «поле – значение»; пустые строки не показываем. */
function Facts({ rows }: { rows: Array<[string, ReactNode]> }) {
  const shown = rows.filter(([, value]) => value !== null && value !== undefined && value !== '');
  if (shown.length === 0) return null;
  return (
    <div className="table-wrap">
      <table className="grid facts">
        <tbody>
          {shown.map(([key, value]) => (
            <tr key={key}>
              <td className="facts__key">{key}</td>
              <td>{value}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** «вложенная_точность» → «вложенная точность». */
function ruLabel(key: string): string {
  return displayText(key.replace(/_/g, ' '));
}

function fmtValue(value: unknown): string {
  if (typeof value === 'boolean') return value ? 'да' : 'нет';
  if (typeof value === 'number') return ruNumber(value, 3);
  return displayText(String(value));
}
