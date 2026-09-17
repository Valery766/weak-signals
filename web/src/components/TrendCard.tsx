import { useState } from 'react';
import { firstSentence, percent } from '../format';
import type { Trend } from '../types';
import { DocumentsTable } from './DocumentsTable';
import { Predictors } from './Predictors';

/** Расшифровка балла: балл = стадия (1–4) + тренд (1–3), методология, раздел 5. */
export function scoreHint(t: Trend): string {
  const stage = t.stage_ru ? `стадия: ${t.stage_ru}` : null;
  const trend = t.trend_ru ? `тренд: ${t.trend_ru}` : null;
  return [stage, trend].filter(Boolean).join(' + ') || 'стадия + тренд';
}

/** Карточка сигнала. По умолчанию свёрнута до заголовка, балла, вероятности и первой фразы. */
export function TrendCard({ trend, defaultOpen = false }: { trend: Trend; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  const card = trend.card ?? {};

  return (
    <article className={'card' + (open ? ' card--open' : '')}>
      <button className="card__head" onClick={() => setOpen(!open)} aria-expanded={open}>
        <div className="card__rank">{trend.rank}</div>
        <div className="card__names">
          <div className="card__name-ru">{trend.name_ru}</div>
          <div className="card__name-en">{trend.name_en}</div>
          {!open && <div className="card__teaser">{firstSentence(card.description)}</div>}
        </div>
        <div className="card__metric card__score">
          <b>{trend.score} / 7</b>
          <span>{scoreHint(trend)}</span>
        </div>
        <div className="card__metric">
          <b>{percent(trend.probability)}</b>
          <span>вероятность сигнала</span>
        </div>
        <div className="card__chevron">{open ? '▲' : '▼'}</div>
      </button>

      {open && (
        <div className="card__body">
          <div className="block">
            <h4>Ключевые предикторы</h4>
            <Predictors items={trend.predictors} />
          </div>

          {card.description && (
            <div className="block">
              <h4>Описание</h4>
              <p>{card.description}</p>
            </div>
          )}
          {card.advantage && (
            <div className="block">
              <h4>Потенциальное преимущество</h4>
              <p>{card.advantage}</p>
            </div>
          )}
          {card.case && (
            <div className="block">
              <h4>Кейс</h4>
              <p>{card.case}</p>
            </div>
          )}
          {card.explanation && (
            <div className="block block--why">
              <h4>Почему это слабый сигнал</h4>
              <p>{card.explanation}</p>
            </div>
          )}
          {card.reports_assessment && (
            <div className="block">
              <h4>Оценки в аналитических отчётах</h4>
              <p>{card.reports_assessment}</p>
            </div>
          )}

          <div className="block">
            <h4>Источники ({trend.documents?.length ?? 0})</h4>
            <DocumentsTable documents={trend.documents} />
          </div>
        </div>
      )}
    </article>
  );
}
