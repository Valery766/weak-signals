import { percent } from '../format';
import type { Trend, TrendCardText } from '../types';

/** Расшифровка балла: балл = стадия (1–4) + тренд (1–3), методология, раздел 5. */
export function scoreHint(t: Trend): string {
  const stage = t.stage_ru ? `стадия: ${t.stage_ru}` : null;
  const trend = t.trend_ru ? `тренд: ${t.trend_ru}` : null;
  return [stage, trend].filter(Boolean).join(' + ') || 'стадия + тренд';
}

/** Текстовые блоки карточки в порядке ТЗ. */
const FIELDS: Array<{ key: keyof TrendCardText; title: string; why?: boolean }> = [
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
  const warnings = normalizeWarnings(trend.card_warnings);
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
              {warning && <span className="tag-bad" title={warning}>не подтверждено ссылкой</span>}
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
  if (trend.evidence_kinds) pills.push({ key: 'kinds', text: `Типов источников: ${trend.evidence_kinds}` });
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
 * Предупреждения по полям карточки приходят либо списком имён полей, либо
 * словарём «поле → чего не хватает». Приводим к одному виду.
 */
function normalizeWarnings(warnings: Trend['card_warnings']): Record<string, string> {
  if (!warnings) return {};
  if (Array.isArray(warnings)) {
    return Object.fromEntries(
      warnings.map((field) => [field, 'сервис не подтвердил это поле ссылкой на документ']),
    );
  }
  return warnings;
}
