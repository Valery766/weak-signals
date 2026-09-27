import { percent } from '../format';
import type { ExcludedItem } from '../types';
import { ORIGIN_HYP, OriginBadge } from './Origin';

/**
 * Таблица исключённых кандидатов с причиной. Одна и та же на странице поиска
 * и в отчёте «Инсайт», чтобы формулировки причин совпадали слово в слово.
 *
 * Причина приходит с бэкенда текстом и показывается как есть: список причин
 * растёт («название не подтверждено», «похоже на заголовок статьи»,
 * наследование зрелости от родительского названия), и интерфейс не должен их
 * перечислять у себя. Выделяем только начало причины — до двоеточия — и по
 * нему же считаем сводку «сколько кандидатов ушло по какой причине».
 */
export function ExcludedTable({ items }: { items: ExcludedItem[] }) {
  const groups = groupByReason(items);
  return (
    <>
      {groups.length > 0 && (
        <p className="excluded__legend">
          {groups.map((g, i) => (
            <span key={g.head}>
              {i > 0 && ' · '}
              {g.head} — {g.count}
            </span>
          ))}
        </p>
      )}
      <div className="table-wrap">
        <table className="grid">
          <thead>
            <tr>
              <th>Технология</th>
              <th className="num">Вероятность</th>
              <th className="num">Балл</th>
              <th>Причина исключения</th>
            </tr>
          </thead>
          <tbody>
            {items.map((it, i) => (
              <ExcludedRow item={it} key={it.name_en + i} />
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function ExcludedRow({ item }: { item: ExcludedItem }) {
  // Балл = стадия (1–4) + тренд (1–3), то есть у посчитанного кандидата он не
  // меньше двух. Ноль означает, что кандидат отсеян до классификатора —
  // показывать за него «вероятность 0 %» было бы неправдой.
  const scored = (item.score ?? 0) > 0 && item.assessed !== false;
  const hint = item.assessed === false
    ? 'источники не дали признаков: вероятность и балл не подтверждены'
    : 'кандидат отсеян до классификатора: модель на нём не считалась';
  return (
    <tr>
      <td>
        <div style={{ fontWeight: 600 }}>
          {item.name_ru}
          {item.knowledge_base && <OriginBadge row={{ origin: 'база знаний' }} short />}
          {item.hypothesis && <OriginBadge row={{ origin: ORIGIN_HYP }} short />}
        </div>
        <div className="card__name-en">{item.name_en}</div>
      </td>
      <td className="num" title={scored ? undefined : hint}>
        {scored ? percent(item.probability) : '—'}
      </td>
      <td className="num" title={scored ? undefined : hint}>
        {scored ? `${item.score} / 7` : '—'}
      </td>
      <td className="reason">
        <Reason text={item.exclusion_reason} />
      </td>
    </tr>
  );
}

/** Причина: начало (до двоеточия) выделяем, остальное — как прислал сервис. */
function Reason({ text }: { text?: string }) {
  if (!text) return <>—</>;
  const cut = text.indexOf(':');
  if (cut < 0) return <b>{text}</b>;
  return (
    <>
      <b>{text.slice(0, cut)}</b>
      {text.slice(cut)}
    </>
  );
}

/** Сводка «причина — сколько»: по убыванию числа, при равенстве — по алфавиту. */
export function groupByReason(items: ExcludedItem[]): Array<{ head: string; count: number }> {
  const counts = new Map<string, number>();
  for (const it of items) {
    const head = reasonHead(it.exclusion_reason);
    if (!head) continue;
    // Длинная причина (например, с названием родительской технологии) в сводку
    // идёт укороченной — полный текст всё равно стоит в таблице.
    const label = head.length > 60 ? `${head.slice(0, 57).trimEnd()}…` : head;
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  return [...counts.entries()]
    .map(([head, count]) => ({ head, count }))
    .sort((a, b) => b.count - a.count || a.head.localeCompare(b.head, 'ru'));
}

export function reasonHead(reason?: string): string {
  if (!reason) return '';
  const cut = reason.indexOf(':');
  return (cut < 0 ? reason : reason.slice(0, cut)).trim();
}
