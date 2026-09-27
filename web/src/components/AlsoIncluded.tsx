import { percent, ruDate } from '../format';
import { displayText } from '../typography';
import type { AlsoIncluded, AlsoSource, HypothesisPassport, KnowledgePassport, Origin } from '../types';
import { OriginBadge } from './Origin';
import { TrustBadge } from './TrustBadge';

/**
 * Раздел «Также признаны слабыми сигналами».
 *
 * Зачем он есть. ТЗ требует ТОП-15, и интерфейс до 21.09.2026 показывал ровно
 * его. Но правила отбора пропускают дальше больше кандидатов, чем пятнадцать:
 * модель признала их слабыми сигналами, ни одно правило исключения их не сняло
 * – им просто не хватило мест. Такая позиция не была видна нигде: в
 * «исключённых» её нет (её никто не исключал), в ТОП её нет (мест нет), и
 * человек, который ищет в выдаче знакомую ему технологию, честно считал, что
 * сервис её не нашёл. Раздел закрывает эту дыру.
 *
 * Чего здесь нет и почему. Карточки с описанием, преимуществом и кейсом у этих
 * позиций не пишутся: ТЗ требует карточку только для ТОП-15, а пишет её
 * языковая модель – это минуты работы и оплаченные токены на каждую позицию.
 * Поэтому показываем только то, что посчитано и проверяемо: вероятность
 * модели, стадию, тренд, причину понижения ранга и первичные документы.
 * Ровно это и сказано в интерфейсе одной строкой – ALSO_NOTE ниже.
 *
 * Поле `also_included` в ответе сервиса появилось 21.09.2026. Прогоны старше
 * его не содержат, а ссылки на их отчёты у жюри останутся: всё, что делает
 * этот модуль, обязано пережить отсутствие поля и мусор в нём.
 */

/** Сколько ссылок показываем у позиции: подтверждение, а не список литературы. */
export const SOURCES_SHOWN = 3;

/** Одна строка раздела, приведённая к единому виду. */
export interface AlsoRow {
  rank: number;
  name_en: string;
  name_ru: string;
  probability?: number;
  stage_ru?: string;
  trend_ru?: string;
  rank_penalty?: string;
  sources: AlsoSource[];
  origin?: Origin;
  knowledge_base?: KnowledgePassport | null;
  hypothesis?: HypothesisPassport | null;
  /** Те же технологии под другими названиями, сведённые в эту позицию. */
  merged_names: string[];
}

/** Строка интерфейса о том, почему у этих позиций нет карточек (ТЗ, п. «ТОП-15»). */
export const ALSO_NOTE =
  'Карточек с описанием у этих позиций нет: ТЗ требует карточку только для ТОП-15, ' +
  'и пишет её языковая модель – это время и деньги на каждую позицию. ' +
  'Показано то, что посчитано и проверяемо: вероятность модели, стадия, тренд, ' +
  'причина понижения ранга и первичные документы.';

/** Что стоит в графе «почему ниже ТОП», когда понижений ранга не было. */
export const NO_PENALTY = 'мест в ТОП не хватило: ранг ниже, чем у позиций выше';

function num(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

function str(value: unknown): string | undefined {
  return typeof value === 'string' && value.trim() ? value.trim() : undefined;
}

/** Документы позиции: короткая форма `sources`, старая – `documents`. */
function sourcesOf(item: AlsoIncluded): AlsoSource[] {
  const raw = Array.isArray(item.sources)
    ? item.sources
    : Array.isArray(item.documents)
      ? item.documents
      : [];
  return raw
    .filter((d): d is AlsoSource => !!d && typeof d === 'object')
    .filter((d) => str(d.title) || str(d.url))
    .slice(0, SOURCES_SHOWN);
}

/**
 * Ответ сервиса → строки раздела.
 *
 * `topCount` – длина ТОП: по ней нумеруются позиции, у которых сервис не
 * прислал ранг. Мусор (не массив, не объекты, позиции без имени) отбрасывается
 * молча: раздел не имеет права уронить страницу с отчётом.
 */
export function alsoRows(items: AlsoIncluded[] | undefined | null, topCount = 0): AlsoRow[] {
  if (!Array.isArray(items)) return [];
  const rows: AlsoRow[] = [];
  for (const item of items) {
    if (!item || typeof item !== 'object') continue;
    const nameEn = str(item.name_en);
    const nameRu = str(item.name_ru);
    if (!nameEn && !nameRu) continue;
    const rank = num(item.rank);
    rows.push({
      rank: rank && rank > 0 ? Math.round(rank) : topCount + rows.length + 1,
      name_en: nameEn ?? '',
      name_ru: nameRu ?? nameEn ?? '',
      probability: num(item.probability),
      stage_ru: str(item.stage_ru),
      trend_ru: str(item.trend_ru),
      rank_penalty: str(item.rank_penalty),
      sources: sourcesOf(item),
      origin: str(item.origin),
      knowledge_base: item.knowledge_base && typeof item.knowledge_base === 'object' ? item.knowledge_base : null,
      hypothesis: item.hypothesis && typeof item.hypothesis === 'object' ? item.hypothesis : null,
      merged_names: Array.isArray(item.merged_names)
        ? item.merged_names.map(str).filter((n): n is string => !!n)
        : [],
    });
  }
  // Порядок задаёт сервис рангом; при равных рангах – по названию, чтобы один
  // и тот же ответ всегда читался одинаково.
  rows.sort((a, b) => a.rank - b.rank || a.name_en.localeCompare(b.name_en));
  return rows;
}

/** Заголовок раздела: «… (позиции 16–29)» – ровно те номера, что в таблице. */
export function alsoHeading(rows: AlsoRow[]): string {
  if (rows.length === 0) return 'Также признаны слабыми сигналами';
  const first = rows[0].rank;
  const last = rows[rows.length - 1].rank;
  const where = first === last ? `позиция ${first}` : `позиции ${first}–${last}`;
  return `Также признаны слабыми сигналами (${where})`;
}

/** Таблица раздела. Одна и та же на странице поиска и в отчёте «Инсайт». */
export function AlsoIncludedTable({ rows }: { rows: AlsoRow[] }) {
  if (rows.length === 0) return null;
  return (
    <div className="table-wrap">
      <table className="grid grid--also">
        <thead>
          <tr>
            <th className="num">№</th>
            <th>Технология</th>
            <th className="num">Вероятность</th>
            <th>Стадия</th>
            <th>Тренд</th>
            <th>Почему ниже ТОП</th>
            <th>Первичные документы</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={`${r.rank}-${r.name_en || r.name_ru}`}>
              <td className="num">{r.rank}</td>
              <td>
                <div className="top__name">
                  {r.name_ru}
                  <OriginBadge row={r} short />
                </div>
                {r.name_en && r.name_en !== r.name_ru && (
                  <div className="card__name-en">{r.name_en}</div>
                )}
                {r.merged_names.length > 0 && (
                  <div className="card__name-en also__merged">
                    те же названия: {r.merged_names.join(', ')}
                  </div>
                )}
              </td>
              <td className="num">{percent(r.probability)}</td>
              <td>{r.stage_ru ?? '–'}</td>
              <td>{r.trend_ru ?? '–'}</td>
              <td className="also__why">{r.rank_penalty ?? NO_PENALTY}</td>
              <td>
                <SourceLinks sources={r.sources} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** До трёх ссылок с датой, типом и уровнем доверия – метаданные те же, что в ТОП. */
function SourceLinks({ sources }: { sources: AlsoSource[] }) {
  if (sources.length === 0) return <span className="muted">ссылок не передано</span>;
  return (
    <ul className="also__docs">
      {sources.map((d, i) => {
        const title = str(d.title) ?? str(d.url) ?? 'документ';
        const url = str(d.url);
        const when = ruDate(str(d.date) ?? str(d.published));
        const kind = str(d.source_type) ?? str(d.source_name);
        const trust = num(d.trust) ?? num(d.trust_level);
        return (
          <li key={(url ?? '') + i}>
            {url ? (
              <a href={url} target="_blank" rel="noopener noreferrer">
                {displayText(title)}
              </a>
            ) : (
              displayText(title)
            )}
            <span className="also__doc-meta">
              {when !== '–' && <> · {when}</>}
              {kind && <> · {displayText(kind)}</>}
            </span>
            {trust ? <TrustBadge level={trust} short /> : null}
          </li>
        );
      })}
    </ul>
  );
}

/**
 * Готовый блок для страницы поиска: заголовок, строка-объяснение и таблица.
 * В отчёте «Инсайт» те же части собраны разметкой документа (ReportPage).
 */
export function AlsoIncludedSection({
  items,
  topCount = 0,
}: {
  items?: AlsoIncluded[] | null;
  topCount?: number;
}) {
  const rows = alsoRows(items, topCount);
  if (rows.length === 0) return null;
  return (
    <section className="also">
      <div className="section-title">
        <h2>{alsoHeading(rows)}</h2>
        <span>модель признала их слабыми сигналами, но мест в ТОП не хватило</span>
      </div>
      <p className="also__note">{ALSO_NOTE}</p>
      <AlsoIncludedTable rows={rows} />
    </section>
  );
}
