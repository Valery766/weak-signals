import { useState } from 'react';
import { firstSentence, percent } from '../format';
import type { Trend } from '../types';
import { CardBlocks, SignalFacts, scoreHint } from './CardBlocks';
import { DocumentsTable } from './DocumentsTable';
import { HypothesisBlock, KnowledgeBlock, OriginBadge } from './Origin';
import { Predictors } from './Predictors';

/** Карточка сигнала. По умолчанию свёрнута до заголовка, балла, вероятности и первой фразы. */
export function TrendCard({ trend, defaultOpen = false }: { trend: Trend; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  const card = trend.card ?? {};

  return (
    <article className={'card' + (open ? ' card--open' : '')}>
      <button className="card__head" onClick={() => setOpen(!open)} aria-expanded={open}>
        <div className="card__rank">{trend.rank}</div>
        <div className="card__names">
          <div className="card__name-ru">
            {trend.name_ru}
            <OriginBadge row={trend} short />
          </div>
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
          <SignalFacts trend={trend} short />

          <div className="block">
            <h4>Ключевые предикторы</h4>
            <Predictors items={trend.predictors} />
          </div>

          {/* Текст карточки — тот же компонент, что и в отчёте «Инсайт». */}
          <CardBlocks trend={trend} />

          {/* Позиция из базы знаний методологов: их формулировка, основание и источники. */}
          <KnowledgeBlock
            kb={trend.knowledge_base}
            probabilityKind={trend.probability_kind}
            featuresSource={trend.features_source}
          />
          {/* Позиция из гипотезы аналитика: что назвала модель и почему; документы — от живого поиска. */}
          <HypothesisBlock hyp={trend.hypothesis} />

          <div className="block">
            <h4>Источники ({trend.documents?.length ?? 0})</h4>
            <DocumentsTable documents={trend.documents} />
          </div>
        </div>
      )}
    </article>
  );
}
