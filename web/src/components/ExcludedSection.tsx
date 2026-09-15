import { useState } from 'react';
import { percent } from '../format';
import type { ExcludedItem } from '../types';

/**
 * Исключённые кандидаты с явной причиной исключения — обязательное требование ТЗ.
 * Секция сворачиваемая, по умолчанию закрыта.
 */
export function ExcludedSection({ items, defaultOpen = false }: { items?: ExcludedItem[]; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  if (!items || items.length === 0) return null;

  return (
    <section className="excluded">
      <button className="excluded__head" onClick={() => setOpen(!open)} aria-expanded={open}>
        <b>Исключённые кандидаты — {items.length}</b>
        <span>проверены и отсеяны: зрелые, стандарты, хайп, общие понятия</span>
        <span className="card__chevron">{open ? '▲' : '▼'}</span>
      </button>
      {open && (
        <div className="excluded__body">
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
                  <tr key={it.name_en + i}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{it.name_ru}</div>
                      <div className="card__name-en">{it.name_en}</div>
                    </td>
                    <td className="num">{percent(it.probability)}</td>
                    <td className="num">{it.score} / 7</td>
                    <td className="reason">{it.exclusion_reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
