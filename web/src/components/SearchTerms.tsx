import { useId, useState } from 'react';
import type { ParsedQuery } from '../types';

/**
 * Стартовые поисковые фразы запроса – то, чем сервис спрашивал источники.
 *
 * Фразы двух сортов, и смешивать их в один абзац через «·» нельзя: узкими
 * (`terms_en`) спрашивают все источники, включая ограниченные по числу
 * запросов, а широкий список (`terms_wide` – те же узкие фразы, дальше
 * стартовые фразы направления и пресс-формулировки `terms_press`) уходит
 * только в бесплатные индексы и бывает вчетверо длиннее.
 *
 * Поэтому узкие фразы стоят первым рядом компактными чипами, а хвост широкого
 * списка свёрнут в строку «ещё N фраз широкого поиска»: жюри видит главное
 * сразу и может раскрыть остальное.
 *
 * Печать: широкий список печатается целиком мелким шрифтом (правило
 * `.terms__wide--closed` в `@media print`). Отчёт – документ, и состав запроса
 * к источникам входит в его доказательную часть; кнопку «ещё N фраз» в бумаге
 * не нажать, а прятать за ней то, чем мы спрашивали, – значит печатать отчёт
 * беднее экрана.
 */
export function SearchTerms({
  parsed,
  label = 'Поисковые термины',
}: {
  parsed?: ParsedQuery;
  label?: string;
}) {
  const [open, setOpen] = useState(false);
  const wideId = useId();

  const narrow = (parsed?.terms_en ?? []).filter((t) => t.trim());
  if (narrow.length === 0) return null;

  // Широкий список начинается узкими фразами – показываем только его хвост,
  // иначе первый ряд повторится под кнопкой слово в слово.
  const seen = new Set(narrow.map((t) => t.trim().toLowerCase()));
  const wide = (parsed?.terms_wide ?? []).filter((t) => {
    const key = t.trim().toLowerCase();
    if (!key || seen.has(key)) return false;
    seen.add(key);
    return true;
  });
  const press = new Set((parsed?.terms_press ?? []).map((t) => t.trim().toLowerCase()));

  return (
    <div className="terms">
      <div className="terms__label">{label}</div>
      <ul className="terms__list">
        {narrow.map((t) => (
          <li className="terms__item" key={t}>
            {t}
          </li>
        ))}
      </ul>

      {wide.length > 0 && (
        <>
          <button
            type="button"
            className="terms__more no-print"
            aria-expanded={open}
            aria-controls={wideId}
            onClick={() => setOpen(!open)}
          >
            {open ? 'свернуть широкий поиск' : `ещё ${wide.length} ${phrases(wide.length)} широкого поиска`}
          </button>
          <div
            id={wideId}
            className={'terms__wide' + (open ? '' : ' terms__wide--closed')}
          >
            <p className="terms__wide-note">
              Широкий список: стартовые фразы направления и формулировки деловой прессы. Ими
              спрашивают только бесплатные индексы – источники с ограничением по числу запросов
              получают узкие фразы выше.
            </p>
            <ul className="terms__list">
              {wide.map((t) => (
                <li
                  className="terms__item terms__item--wide"
                  key={t}
                  title={press.has(t.trim().toLowerCase()) ? 'формулировка деловой прессы' : undefined}
                >
                  {t}
                </li>
              ))}
            </ul>
          </div>
        </>
      )}
    </div>
  );
}

function phrases(n: number): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return 'фраза';
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return 'фразы';
  return 'фраз';
}
