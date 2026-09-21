import { percent } from '../format';
import type { Trend } from '../types';

/** Расшифровка балла: балл = стадия (1–4) + тренд (1–3), методология, раздел 5. */
export function scoreHint(t: Trend): string {
  const stage = t.stage_ru ? `стадия: ${t.stage_ru}` : null;
  const trend = t.trend_ru ? `тренд: ${t.trend_ru}` : null;
  return [stage, trend].filter(Boolean).join(' + ') || 'стадия + тренд';
}

/** Поля карточки, в которых лежит текст (в отличие от списка оговорок). */
export type CardTextField = 'description' | 'advantage' | 'case' | 'explanation' | 'reports_assessment';

/** Текстовые блоки карточки в порядке ТЗ. */
const FIELDS: Array<{ key: CardTextField; title: string; why?: boolean }> = [
  { key: 'description', title: 'Описание' },
  { key: 'advantage', title: 'Потенциальное преимущество' },
  { key: 'case', title: 'Кейс' },
  { key: 'explanation', title: 'Почему это слабый сигнал', why: true },
];

/**
 * Текст карточки сигнала: описание, преимущество, кейс, объяснение, оценки в
 * аналитических отчётах и пометка «автоперевод».
 *
 * Компонент один на свёрнутую карточку и на отчёт «Инсайт»: жюри видит в обоих
 * местах одни и те же блоки, одни и те же подписи и одну и ту же пометку
 * происхождения текста.
 */
export function CardBlocks({ trend }: { trend: Trend }) {
  const card = trend.card ?? {};
  const warnings = collectWarnings(trend).byField;
  return (
    <>
      {FIELDS.map((f) => {
        const text = (card[f.key] ?? '').trim();
        if (!text) return null;
        const warning = warnings[f.key];
        return (
          <div className={f.why ? 'block block--why' : 'block'} key={f.key}>
            <h4>
              {f.title}
              {warning && (
                <span className="tag-bad" title={warning}>
                  {warning === UNCONFIRMED ? 'не подтверждено ссылкой' : 'с оговоркой'}
                </span>
              )}
            </h4>
            <p>{text}</p>
          </div>
        );
      })}
      <ReportsAssessment trend={trend} />
      <TranslationNote trend={trend} />
    </>
  );
}

/**
 * Оценки в аналитических отчётах — отдельное требование ТЗ. Показываем всегда,
 * когда есть что показать: либо текст оценки, либо сами отчёты среди
 * подтверждений. И честно пишем, на чём оценка держится: если документов из
 * каталога отчётов нет, текст оценки собран по остальным источникам.
 */
function ReportsAssessment({ trend }: { trend: Trend }) {
  const text = (trend.card?.reports_assessment ?? '').trim();
  const n = trend.report_sources ?? 0;
  if (!text && n === 0) return null;
  return (
    <div className="block">
      <h4>Оценки в аналитических отчётах</h4>
      {text ? <p>{text}</p> : <p className="muted">Отдельной оценки по этому сигналу в отчётах нет.</p>}
      <p className="block__note">
        {n > 0
          ? `Документов из каталога аналитических отчётов среди подтверждений: ${n}.`
          : 'Среди подтверждений нет документов из каталога аналитических отчётов — оценка собрана по остальным источникам.'}
      </p>
    </div>
  );
}

/**
 * Пометка «автоперевод» — требование ТЗ и AGENTS.md: русский текст помечается,
 * оригинальные название, ссылка, дата и язык остаются в таблице источников.
 * Здесь пометка относится ко всей карточке, в таблице источников — к каждому
 * резюме; формулировка и стиль одни и те же в карточке и в отчёте.
 */
function TranslationNote({ trend }: { trend: Trend }) {
  const docs = trend.documents ?? [];
  const foreign = docs.filter((d) => d.auto_translated || (d.language && d.language !== 'ru'));
  if (foreign.length === 0) return null;
  return (
    <p className="block__note block__note--auto">
      <span className="tag-auto">автоперевод</span>
      Русский текст составлен сервисом по иностранным документам ({foreign.length} из {docs.length});
      оригинальные название, ссылка, дата и язык сохранены в таблице источников.
    </p>
  );
}

/**
 * Факты сигнала одной строкой. `short` — для свёрнутой карточки, где балл и
 * вероятность уже стоят в шапке.
 */
export function SignalFacts({ trend, short = false }: { trend: Trend; short?: boolean }) {
  const pills: Array<{ key: string; text: string; bad?: boolean }> = [];
  if (!short) {
    pills.push({ key: 'score', text: `Балл: ${trend.score} / 7 — ${scoreHint(trend)}` });
    pills.push({ key: 'prob', text: `Вероятность слабого сигнала: ${percent(trend.probability)}` });
  }
  pills.push({ key: 'docs', text: `Документов-подтверждений: ${trend.documents?.length ?? 0}` });
  // Само НАЗВАНИЕ технологии тоже должно быть подтверждено: сколько документов
  // и сколько разных издателей его пишут. Одно издание — ещё не название.
  if (!short && trend.name_evidence) {
    const { documents: nd, publishers: np } = trend.name_evidence;
    if (nd !== undefined || np !== undefined) {
      pills.push({
        key: 'name-evidence',
        text: `Название подтверждено: документов ${nd ?? '—'}, издателей ${np ?? '—'}`,
      });
    }
  }
  if (trend.evidence_kinds) pills.push({ key: 'kinds', text: `Типов источников: ${trend.evidence_kinds}` });
  // Имена, сведённые в эту позицию канонизацией: та же технология под другим
  // названием. Показываем их рядом с позицией — по названиям выдачу сверяют
  // со сторонними списками сигналов, и пропасть не должно ни одно.
  if (trend.merged_names?.length) {
    pills.push({ key: 'merged', text: `Те же названия: ${trend.merged_names.join(', ')}` });
  }
  if (trend.paper_share !== undefined) {
    pills.push({ key: 'papers', text: `Доля научных подтверждений: ${percent(trend.paper_share)}` });
  }
  // Понижений ранга может быть несколько: сервис присылает их одной строкой
  // через «;» — показываем каждое отдельной пометкой.
  for (const [i, note] of (trend.rank_penalty ?? '').split(';').entries()) {
    const text = note.trim();
    if (text) pills.push({ key: `penalty-${i}`, text: `Ранг понижен: ${text}`, bad: true });
  }
  return (
    <div className="report-facts">
      {pills.map((p) => (
        <span className={p.bad ? 'pill pill--warn' : 'pill'} key={p.key}>
          {p.text}
        </span>
      ))}
    </div>
  );
}

/**
 * Оговорки сервиса к тексту карточки.
 *
 * Бэкенд кладёт их внутрь `card.card_warnings` (там они приходят целыми
 * фразами: «кейс без названного исполнителя — поле очищено»), а ранняя версия
 * контракта отдавала список имён полей на самом сигнале. Разбираем обе формы
 * и обе раскладываем на два вида: пометка у конкретного поля и общий список
 * оговорок — в отчёте жюри должно видеть все, а не только привязанные к полю.
 */
export interface CardWarnings {
  /** Поле карточки → чем сервис его оговорил. */
  byField: Record<string, string>;
  /** Все оговорки подряд, в том виде, в каком их прислал сервис. */
  notes: string[];
}

/** Оговорка по умолчанию: пришло одно имя поля, без объяснения. */
const UNCONFIRMED = 'сервис не подтвердил это поле ссылкой на документ';

/** По какому слову в начале оговорки понятно, о каком поле карточки речь. */
const WARNING_FIELDS: Array<{ key: CardTextField; words: string[] }> = [
  { key: 'description', words: ['описание'] },
  { key: 'advantage', words: ['преимущество', 'выгода'] },
  { key: 'case', words: ['кейс'] },
  { key: 'explanation', words: ['объяснение', 'почему это слабый сигнал'] },
  { key: 'reports_assessment', words: ['оценка в аналитических отчётах', 'аналитические отчёты', 'отчёты'] },
];

export function collectWarnings(trend: Trend): CardWarnings {
  const raw: Array<[string, string]> = [];
  for (const source of [trend.card?.card_warnings, trend.card_warnings]) {
    if (!source) continue;
    if (Array.isArray(source)) raw.push(...source.map((w) => ['', String(w)] as [string, string]));
    else raw.push(...Object.entries(source).map(([k, v]) => [k, String(v)] as [string, string]));
  }

  const byField: Record<string, string> = {};
  const notes: string[] = [];
  for (const [key, text] of raw) {
    const note = text.trim();
    if (!note) continue;
    // Ключ словаря — имя поля; в списке имя поля может стоять и вместо текста.
    const field = key ? key : fieldOfWarning(note);
    if (field) {
      const message = key || note !== field ? note : UNCONFIRMED;
      byField[field] = byField[field] ? `${byField[field]}; ${message}` : message;
      if (!notes.includes(message)) notes.push(message);
    } else if (!notes.includes(note)) {
      notes.push(note);
    }
  }
  return { byField, notes };
}

/** Имя поля по тексту оговорки: либо оно само имя, либо первое слово фразы. */
function fieldOfWarning(note: string): string | null {
  const lower = note.toLowerCase();
  for (const f of WARNING_FIELDS) {
    if (lower === f.key) return f.key;
    if (f.words.some((w) => lower.startsWith(w))) return f.key;
  }
  return null;
}

/**
 * Блок «Оговорки сервиса»: чего сервис не подтвердил и что вычистил из текста.
 * В отчёте он обязателен — жюри читает документ без возможности переспросить.
 */
export function CardWarningsBlock({ trend }: { trend: Trend }) {
  const { notes } = collectWarnings(trend);
  if (notes.length === 0) return null;
  return (
    <div className="block block--warn">
      <h4>Оговорки сервиса к тексту</h4>
      <ul className="notes">
        {notes.map((n) => (
          <li key={n}>{n}</li>
        ))}
      </ul>
    </div>
  );
}
