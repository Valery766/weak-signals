// Мелкие форматтеры: проценты, даты, склонения. Всё – по-русски.

export function percent(p: number | undefined, digits = 0): string {
  if (p === undefined || p === null || Number.isNaN(p)) return '–';
  return `${(p * 100).toFixed(digits)} %`;
}

/** Число по-русски: целое как есть, дробное – не больше `digits` знаков. */
export function ruNumber(value: number | null | undefined, digits = 2): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '–';
  if (Number.isInteger(value)) return value.toLocaleString('ru-RU');
  return value.toLocaleString('ru-RU', { maximumFractionDigits: digits });
}

export function seconds(s: number | undefined): string {
  if (s === undefined || s === null) return '–';
  if (s >= 60) return `${Math.floor(s / 60)} мин ${Math.round(s % 60)} с`;
  // Дробная часть – через запятую: документ читают по-русски.
  return `${s.toFixed(1).replace('.', ',')} с`;
}

/** Дата вида 2026-04-14 → 14.04.2026; неизвестный формат отдаём как есть. */
export function ruDate(iso: string | undefined): string {
  if (!iso) return '–';
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso);
  return m ? `${m[3]}.${m[2]}.${m[1]}` : iso;
}

export function ruDateTime(ms: number): string {
  const d = new Date(ms);
  const p = (n: number) => String(n).padStart(2, '0');
  return `${p(d.getDate())}.${p(d.getMonth() + 1)}.${d.getFullYear()}, ${p(d.getHours())}:${p(d.getMinutes())}`;
}

/** Отметка времени из ответа сервиса (ISO) → «22.09.2026, 09:14». Мусор – прочерк. */
export function ruDateTimeIso(iso: string | null | undefined): string {
  if (!iso) return '–';
  const ms = Date.parse(iso);
  return Number.isNaN(ms) ? '–' : ruDateTime(ms);
}

/** Первая фраза описания – для свёрнутой карточки. */
export function firstSentence(text: string | undefined, limit = 190): string {
  if (!text) return '';
  const clean = text.replace(/\s+/g, ' ').trim();
  const dot = clean.search(/[.!?]\s/);
  const cut = dot > 60 && dot < limit ? dot + 1 : Math.min(clean.length, limit);
  return clean.slice(0, cut) + (cut < clean.length ? '…' : '');
}

export const LANGUAGES: Record<string, string> = {
  en: 'англ.',
  ru: 'рус.',
  de: 'нем.',
  fr: 'фр.',
  zh: 'кит.',
};

export function langRu(code: string | undefined): string {
  if (!code) return '–';
  return LANGUAGES[code] ?? code;
}

/** Подписи уровней доверия – из docs/methodology.md, раздел 2. */
export const TRUST_LABELS: Record<number, string> = {
  1: 'рецензируемое / патенты',
  2: 'деловые и профильные СМИ',
  3: 'код / вендоры / стартапы',
  4: 'соцсети / агрегаторы',
};

export const TRUST_HINTS: Record<number, string> = {
  1: 'OpenAlex, arXiv, Crossref, патенты EPO – подтверждение технической сути',
  2: 'TechCrunch, 45 RSS-лент деловых и профильных СМИ, Википедия – стадия и внимание рынка',
  3: 'GitHub, Hugging Face, Y Combinator, блоги вендоров – переход в код, продукты и стартапы',
  4: 'соцсети и агрегаторы – только как подтверждение, никогда как единственное основание',
};
