import { useState } from 'react';
import type { ExcludedItem } from '../types';
import { ExcludedTable } from './ExcludedTable';

/**
 * Исключённые кандидаты с явной причиной исключения – обязательное требование ТЗ.
 * Секция сворачиваемая, по умолчанию закрыта; таблица общая с отчётом «Инсайт».
 */
export function ExcludedSection({ items, defaultOpen = false }: { items?: ExcludedItem[]; defaultOpen?: boolean }) {
  const [open, setOpen] = useState(defaultOpen);
  if (!items || items.length === 0) return null;

  return (
    <section className="excluded">
      <button className="excluded__head" onClick={() => setOpen(!open)} aria-expanded={open}>
        <b>Исключённые кандидаты – {items.length}</b>
        <span>проверены и отсеяны: причина у каждого своя и видна в таблице</span>
        <span className="card__chevron">{open ? '▲' : '▼'}</span>
      </button>
      {open && (
        <div className="excluded__body">
          <ExcludedTable items={items} />
        </div>
      )}
    </section>
  );
}
