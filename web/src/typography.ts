/** Типографика экранного текста. Ссылки и фрагменты кода сохраняются дословно. */
export function displayText(text: string): string {
  return text.replace(
    /```[\s\S]*?```|~~~[\s\S]*?~~~|(`+)[\s\S]*?\1|\]\((?:[^()]|\([^()]*\))*\)|(?:[a-z][a-z\d+.-]*:\/\/|mailto:|www\.)[^\s<>"'`]+|[^\s<>"'`]*\/[^\s<>"'`]+|\u2014/gi,
    (part) => part === '\u2014' ? '\u2013' : part,
  );
}

type TextFields = { readonly [field: string]: true | TextFields };

const coefficient: TextFields = { ru: true };
const passport: TextFields = { area: true, name: true, why: true, stage: true, trend: true };
const hypothesis: TextFields = {
  name_en: true, why: true, where: true, aliases: true, anchor: true, companies_hint: true,
};
const card: TextFields = {
  description: true, advantage: true, case: true, explanation: true,
  reports_assessment: true, card_warnings: true,
};
const trend: TextFields = {
  name_en: true, name_ru: true, stage_ru: true, trend_ru: true, rank_penalty: true,
  merged_names: true, merged_reason: true, probability_kind: true,
  card, card_warnings: true, predictors: coefficient,
  documents: { summary_ru: true }, knowledge_base: passport, hypothesis,
};
const stats: TextFields = {
  classifier: { name: true },
  источники: { '*': { название: true, причина: true } },
  предупреждения_источников: true, режим: true, глубина_снижена: true,
  knowledge_base: { title: true, area: true, lost: true },
  hypotheses: { title: true, error: true, lost: true },
};
const result: TextFields = {
  query: true, parsed: { area: true, topic_ru: true }, stats,
  trends: trend, also_included: trend,
  excluded: { name_en: true, name_ru: true, exclusion_reason: true },
  feature_names_ru: true,
};

// Только перечисленные поля являются экранным текстом. Ключи объектов,
// URL, id, file, model URI, команды, признаки и оригиналы документов не трогаем.
const fields = {
  job: { stage: true, log: true, error: true, area: true, result },
  jobs: { query: true, error: true, area: true },
  result,
  model: {
    report_md: true, classify_rule: true, stage2_rule: true, warnings: true,
    coefficients: coefficient,
    models: { '*': {
      name: true, role: true, used_for: true, live_terms: true, checks: true,
      coefficients: coefficient,
    } },
  },
  sources: { sources: { name: true } },
  watchdog: { итог: true, тревоги: true, вердикты: { текст: true } },
} satisfies Record<string, TextFields>;

function project(value: unknown, selected: true | TextFields): unknown {
  if (typeof value === 'string') return selected === true ? displayText(value) : value;
  if (Array.isArray(value)) return value.map((item) => project(item, selected));
  if (!value || typeof value !== 'object') return value;
  return Object.fromEntries(Object.entries(value).map(([key, item]) => {
    const field = selected === true ? true
      : Object.prototype.hasOwnProperty.call(selected, key) ? selected[key] : selected['*'];
    return [key, field ? project(item, field) : item];
  }));
}

/** Копия ответа для UI: исходный JSON и неперечисленные поля не изменяются. */
export function displayData<T>(value: T, kind: keyof typeof fields): T {
  return project(value, fields[kind]) as T;
}

/** В структурированной ошибке форматируем сообщения, но не input/loc/id/url. */
export function displayError(detail: unknown): string {
  if (typeof detail === 'string') return displayText(detail);
  function messages(value: unknown): unknown {
    if (Array.isArray(value)) return value.map(messages);
    if (!value || typeof value !== 'object') return value;
    return Object.fromEntries(Object.entries(value).map(([key, item]) => {
      if (!['msg', 'message', 'error', 'detail', 'errors'].includes(key)) return [key, item];
      return [key, typeof item === 'string' ? displayText(item) : messages(item)];
    }));
  }
  return JSON.stringify(messages(detail));
}
