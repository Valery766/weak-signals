import { useEffect, useState } from 'react';
import { displayText } from '../typography';
import type { HypothesesStats, HypothesisPassport, KnowledgePassport, KnowledgeStats, Origin } from '../types';

/**
 * Происхождение позиции: живой поиск, база знаний методологов, гипотеза
 * аналитика или сочетание путей.
 *
 * База знаний – второй канал кандидатов этапа 2: размеченные сигналы датасета
 * по теме запроса проходят тот же конвейер, что и находки живого поиска
 * (подтверждения в открытых источниках в реальном времени, модель, правила,
 * ранг), и без живых подтверждений в выдачу не попадают. Жюри сверяет выдачу
 * со своим списком, поэтому у каждой позиции написано, откуда она: чтобы
 * «сигнал методологов, подтверждённый сегодня» и «находка алгоритма» читались
 * как два разных утверждения, а не смешивались в одно.
 *
 * Гипотезы аналитика – третий канал (с 25.09.2026): языковая модель по теме
 * называет узкие технологии, каждая проверяется живым поиском, и позиция
 * появляется только под найденные документы. Гипотеза – вход поиска, не
 * выдача; без документа позиции нет. Пометка нужна по той же причине, что и
 * у базы знаний: жюри должно видеть, откуда пришло имя.
 *
 * Поля `origin` и `knowledge_base` появились 22.09.2026, `hypothesis` –
 * 25.09.2026. У прогонов старше их нет – это «живой поиск», и пометка не
 * рисуется вовсе.
 */

export const ORIGIN_KB = 'база знаний';
export const ORIGIN_BOTH = 'живой поиск и база знаний';
export const ORIGIN_HYP = 'гипотеза аналитика, подтверждена поиском';
export const ORIGIN_HYP_BOTH = 'живой поиск и гипотеза аналитика';

/** Одно объяснение канала гипотез на все места интерфейса и отчёт. */
export const HYP_NOTE =
  'Гипотезы аналитика: языковая модель по названию темы называет узкие технологии, и каждая ' +
  'проверяется живым поиском в открытых источниках. Гипотеза – вход поиска, а не выдача: ' +
  'позиция появляется только под два независимых документа, найденных в момент запроса; ' +
  'неподтверждённые гипотезы названы в исключённых с причиной. Датасет методологов в ' +
  'генерации не участвует.';

/** Ключ, под которым страница поиска помнит выбор флажка гипотез в этом браузере. */
export const HYP_FLAG_KEY = 'ws.hypotheses';

/** Ключ, под которым страница поиска помнит выбор флажка в этом браузере. */
export const KB_FLAG_KEY = 'ws.useKnowledgeBase';

/** Строка одного объяснения на все места интерфейса и отчёт. */
export const KB_NOTE =
  'Сверка с реестром – режим аналитика, по умолчанию выключен: в основной выдаче только то, ' +
  'что находит живой поиск. При включении сервис берёт известные сигналы реестра методологов ' +
  'по теме запроса и проверяет каждый живым поиском в открытых источниках; без двух независимых ' +
  'подтверждений сигнал в выдачу не попадает, а у каждой позиции написано, откуда она.';

type OriginRow = {
  origin?: Origin;
  knowledge_base?: KnowledgePassport | null;
  hypothesis?: HypothesisPassport | null;
};

export function isFromKnowledgeBase(row: OriginRow): boolean {
  return !!row.knowledge_base || row.origin === ORIGIN_KB || row.origin === ORIGIN_BOTH;
}

export function isFromHypothesis(row: OriginRow): boolean {
  return !!row.hypothesis || row.origin === ORIGIN_HYP || row.origin === ORIGIN_HYP_BOTH;
}

function originLabel(row: OriginRow): string {
  if (row.origin === ORIGIN_BOTH || row.knowledge_base?.found_by_search) return 'живой поиск + база знаний';
  if (row.origin === ORIGIN_KB || row.knowledge_base) return 'база знаний методологов';
  if (row.origin === ORIGIN_HYP_BOTH || row.hypothesis?.found_by_search) return 'живой поиск + гипотеза аналитика';
  if (row.origin === ORIGIN_HYP || row.hypothesis) return 'гипотеза аналитика, подтверждена поиском';
  return '';
}

/** Пометка происхождения. Для позиций живого поиска ничего не рисует. */
export function OriginBadge({ row, short = false }: { row: OriginRow; short?: boolean }) {
  const label = originLabel(row);
  if (!label) return null;
  if (isFromKnowledgeBase(row)) {
    const title = row.knowledge_base?.found_by_search
      ? 'живой поиск нашёл эту технологию сам, и она же есть в разметке методологов'
      : 'сигнал из разметки методологов, подтверждённый живым поиском в момент запроса';
    return (
      <span className="pill pill--kb" title={title}>
        {short ? 'база знаний' : label}
      </span>
    );
  }
  const title = row.hypothesis?.found_by_search || row.origin === ORIGIN_HYP_BOTH
    ? 'живой поиск нашёл эту технологию сам, и её же назвала гипотезой языковая модель'
    : 'гипотеза аналитика: технологию назвала языковая модель по теме, документы под неё нашёл живой поиск в момент запроса';
  return (
    <span className="pill pill--hyp" title={title}>
      {short ? 'гипотеза' : label}
    </span>
  );
}

/** Паспорт гипотезы аналитика – внутри раскрытой карточки и в отчёте. */
export function HypothesisBlock({ hyp }: { hyp?: HypothesisPassport | null }) {
  if (!hyp) return null;
  const aliases = (hyp.aliases ?? []).filter(Boolean);
  const firms = (hyp.companies_hint ?? []).filter(Boolean);
  return (
    <div className="block hyp-block">
      <h4>Гипотеза аналитика</h4>
      <div className="kb-block__grid">
        {hyp.name_en && (
          <>
            <span className="kb-block__k">Как назвала модель</span>
            <span>{hyp.name_en}</span>
          </>
        )}
        {hyp.why && (
          <>
            <span className="kb-block__k">Почему ранняя стадия</span>
            <span>{hyp.why}</span>
          </>
        )}
        {hyp.where && (
          <>
            <span className="kb-block__k">Где искать</span>
            <span>{hyp.where}</span>
          </>
        )}
        {aliases.length > 0 && (
          <>
            <span className="kb-block__k">Синонимы для поиска</span>
            <span>{aliases.join(', ')}</span>
          </>
        )}
        {hyp.anchor && (
          <>
            <span className="kb-block__k">Якорь для поиска (слова модели)</span>
            <span>{hyp.anchor}</span>
          </>
        )}
        {firms.length > 0 && (
          <>
            <span className="kb-block__k">Компании (подсказка модели, не подтверждение)</span>
            <span>{firms.join(', ')}</span>
          </>
        )}
        {typeof hyp.confidence === 'number' && (
          <>
            <span className="kb-block__k">Уверенность модели, что документы найдутся</span>
            <span>{Math.round(hyp.confidence * 100)} %</span>
          </>
        )}
        {hyp.model && (
          <>
            <span className="kb-block__k">Модель</span>
            <span>{hyp.model}</span>
          </>
        )}
      </div>
      <p className="kb-block__note">
        {hyp.found_by_search
          ? 'Живой поиск вынес эту технологию сам; языковая модель независимо назвала её гипотезой по теме. '
          : 'Имя пришло от языковой модели как гипотеза по теме; все документы выше найдены живым поиском в момент запроса. '}
        Гипотеза – вход поиска, не выдача: без документа позиции нет.
      </p>
    </div>
  );
}

/** Сводка по гипотезам аналитика в строке счётчиков и в отчёте. */
export function hypothesesSummary(h?: HypothesesStats): string {
  if (!h || !h.checked) return '';
  const confirmed = h.confirmed ?? (h.in_top ?? 0) + (h.below_top ?? 0);
  const lost = h.lost?.length ? `; не дошли ни до выдачи, ни до исключённых: ${h.lost.join(', ')}` : '';
  return `подтверждено документами ${confirmed} из ${h.checked} проверенных гипотез (предложено ${h.generated ?? h.checked})${lost}`;
}

/**
 * Флажок «гипотезы аналитика» на странице поиска. По умолчанию включён – так
 * настроен и сервис; выключенный флажок – проверка «что извлекается только из
 * документов», и её результат лежит в кэше отдельно.
 */
export function HypothesesToggle({
  value,
  onChange,
  disabled,
}: {
  value: boolean;
  onChange: (v: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <label className="kb-toggle" title={HYP_NOTE}>
      <input
        type="checkbox"
        checked={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span>
        Гипотезы аналитика
        <small>
          {value
            ? 'включены (по умолчанию): модель называет узкие технологии по теме, каждая проверяется живым поиском; без документа позиции нет'
            : 'выключены: кандидаты только из найденных документов'}
        </small>
      </span>
    </label>
  );
}

/** Значение флажка гипотез с памятью браузера; по умолчанию включён. */
export function useHypothesesFlag(): [boolean, (v: boolean) => void] {
  const [value, setValue] = useState<boolean>(() => {
    try {
      const raw = localStorage.getItem(HYP_FLAG_KEY);
      return raw === null ? true : raw === '1';
    } catch {
      return true;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(HYP_FLAG_KEY, value ? '1' : '0');
    } catch {
      /* приватное окно или запрет на хранение – флажок живёт до перезагрузки */
    }
  }, [value]);
  return [value, setValue];
}

/** Паспорт из разметки методологов – внутри раскрытой карточки и в отчёте. */
export function KnowledgeBlock({
  kb,
  probabilityKind,
  featuresSource,
}: {
  kb?: KnowledgePassport | null;
  probabilityKind?: string;
  featuresSource?: string;
}) {
  if (!kb) return null;
  const sources = (kb.sources ?? []).filter((s) => s?.url || s?.title);
  return (
    <div className="block kb-block">
      <h4>Из базы знаний методологов</h4>
      <div className="kb-block__grid">
        {kb.name && (
          <>
            <span className="kb-block__k">Формулировка методологов</span>
            <span>{kb.name}</span>
          </>
        )}
        {kb.why && (
          <>
            <span className="kb-block__k">Почему слабый сигнал</span>
            <span>{kb.why}</span>
          </>
        )}
        {(kb.stage || kb.trend) && (
          <>
            <span className="kb-block__k">Стадия и тренд по разметке</span>
            <span>
              {[kb.stage, kb.trend].filter(Boolean).join(' · ')}
            </span>
          </>
        )}
        {sources.length > 0 && (
          <>
            <span className="kb-block__k">Источники разметки</span>
            <span>
              {sources.map((s, i) => (
                <span key={(s.url ?? '') + i}>
                  {i > 0 && '; '}
                  {s.url ? (
                    <a href={s.url} target="_blank" rel="noopener noreferrer">
                      {displayText(s.title || s.url)}
                    </a>
                  ) : (
                    s.title && displayText(s.title)
                  )}
                  {s.year ? ` (${s.year})` : ''}
                </span>
              ))}
            </span>
          </>
        )}
        {probabilityKind && (
          <>
            <span className="kb-block__k">Вероятность модели</span>
            <span>{probabilityKind}</span>
          </>
        )}
        {featuresSource && (
          <>
            <span className="kb-block__k">Признаки</span>
            <span>{displayText(featuresSource)}</span>
          </>
        )}
      </div>
      <p className="kb-block__note">
        {kb.found_by_search
          ? 'Живой поиск вынес эту технологию сам; здесь – как её описали методологи. '
          : 'Технология взята из разметки методологов; подтверждения выше найдены живым поиском в момент запроса. '}
        Ссылки разметки проверяются при каждом запросе: те, что открываются, стоят среди источников
        с пометкой «источник разметки методологов».
      </p>
    </div>
  );
}

/** Сводка по базе знаний в строке счётчиков и в отчёте. */
export function knowledgeSummary(kb?: KnowledgeStats): string {
  if (!kb || !kb.signals) return '';
  const confirmed = kb.confirmed ?? (kb.in_top ?? 0) + (kb.below_top ?? 0);
  const lost = kb.lost?.length ? `; не дошли ни до выдачи, ни до исключённых: ${kb.lost.join(', ')}` : '';
  return `подтверждено ${confirmed} из ${kb.signals} сигналов методологов по теме «${kb.area ?? '–'}»${lost}`;
}

/**
 * Флажок «сверка с реестром методологов» на странице поиска. Выбор запоминается
 * в этом браузере; по умолчанию выключен – так настроен и сервис: основная
 * выдача строится только живым поиском.
 */
export function KnowledgeToggle({
  value,
  onChange,
  disabled,
}: {
  value: boolean;
  onChange: (v: boolean) => void;
  disabled?: boolean;
}) {
  return (
    <label className="kb-toggle" title={KB_NOTE}>
      <input
        type="checkbox"
        checked={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
      />
      <span>
        Сверка с реестром методологов
        <small>
          {value
            ? 'режим аналитика: известные сигналы по теме проверяются живым поиском и идут первыми'
            : 'выключена (по умолчанию): в выдаче только то, что находит живой поиск'}
        </small>
      </span>
    </label>
  );
}

/** Значение флажка с памятью браузера; чтение и запись не обязаны удаваться. */
export function useKnowledgeFlag(): [boolean, (v: boolean) => void] {
  const [value, setValue] = useState<boolean>(() => {
    try {
      const raw = localStorage.getItem(KB_FLAG_KEY);
      return raw === null ? false : raw === '1';
    } catch {
      return false;
    }
  });
  useEffect(() => {
    try {
      localStorage.setItem(KB_FLAG_KEY, value ? '1' : '0');
    } catch {
      /* приватное окно или запрет на хранение – флажок живёт до перезагрузки */
    }
  }, [value]);
  return [value, setValue];
}
