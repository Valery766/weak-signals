import { langRu, ruDate } from '../format';
import type { SourceDocument } from '../types';
import { displayText } from '../typography';
import { TrustBadge } from './TrustBadge';

/** Таблица источников сигнала: метаданные документа + русское резюме. */
export function DocumentsTable({ documents }: { documents?: SourceDocument[] }) {
  if (!documents || documents.length === 0) return <p className="muted">источники не переданы</p>;
  return (
    <div className="table-wrap">
      {/* grid--docs выключает чередование строк: документ и его русское резюме
          стоят двумя строками подряд и читаются как одна. */}
      <table className="grid grid--docs">
        <thead>
          <tr>
            <th>Название</th>
            <th>Дата</th>
            <th>Тип</th>
            <th>Источник</th>
            <th>Язык</th>
            <th>Доверие</th>
          </tr>
        </thead>
        <tbody>
          {documents.map((d, i) => (
            <DocumentRows doc={d} key={(d.url ?? '') + i} />
          ))}
        </tbody>
      </table>
    </div>
  );
}

function DocumentRows({ doc }: { doc: SourceDocument }) {
  const summary = doc.summary_ru?.trim();
  const language = doc.language?.toLowerCase().replace('_', '-').split('-')[0];
  const foreign = Boolean(language && language !== 'ru');
  const text = summary || (foreign
    ? 'Русское резюме не получено. Оригинал доступен по ссылке на источник.'
    : doc.snippet);
  // Ссылка из разметки методологов, проверенная в момент запроса: жюри должно
  // видеть, что это их же источник, и когда он открывался в последний раз.
  const reference = typeof doc.extra?.reference === 'string' ? doc.extra.reference : '';
  const checked = typeof doc.extra?.reference_checked === 'string' ? doc.extra.reference_checked : '';
  return (
    <>
      <tr className={text ? 'doc-main' : undefined}>
        <td>
          {doc.url ? (
            <a href={doc.url} target="_blank" rel="noopener noreferrer">
              {displayText(doc.title ?? '')}
            </a>
          ) : (
            displayText(doc.title ?? '')
          )}
          {reference && (
            <div className="doc-reference" title={checked ? `ссылка проверена ${ruDate(checked)}` : undefined}>
              {displayText(reference)}
              {checked ? `, проверен ${ruDate(checked)}` : ''}
            </div>
          )}
        </td>
        <td>{ruDate(doc.published)}</td>
        <td>{displayText(doc.source_type ?? '–')}</td>
        <td>{displayText(doc.source_name ?? '–')}</td>
        <td>{langRu(doc.language)}</td>
        <td>
          <TrustBadge level={doc.trust_level} />
        </td>
      </tr>
      {text && (
        <tr className="doc-summary">
          <td colSpan={6}>
            <div className="summary-ru">
              {summary && doc.auto_translated && <span className="tag-auto">автоперевод</span>}
              {displayText(text)}
            </div>
          </td>
        </tr>
      )}
    </>
  );
}
