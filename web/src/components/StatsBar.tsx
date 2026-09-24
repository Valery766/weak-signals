import { seconds } from '../format';
import type { Stats } from '../types';
import { HYP_NOTE, KB_NOTE } from './Origin';

/** Строка счётчиков по итогам запроса. */
export function StatsBar({ stats }: { stats?: Stats }) {
  if (!stats) return null;
  const used = stats.sources_used ?? [];
  const cells: Array<{ value: string; label: string; accent?: boolean; title?: string }> = [
    { value: num(stats.documents), label: 'документов обработано' },
    { value: String(used.length || '—'), label: 'источников', title: used.join(', ') },
    { value: num(stats.candidates), label: 'кандидатов' },
    // «включено» — это все кандидаты, прошедшие правила, а не длина ТОП:
    // в ТОП выводится не больше пятнадцати из них, остальные — разделом ниже.
    { value: num(stats.included), label: 'признано сигналами', accent: true,
      title: 'кандидаты, прошедшие правила отбора: в ТОП показаны первые пятнадцать, остальные — в разделе «Также признаны слабыми сигналами»' },
    { value: num(stats.excluded), label: 'исключено' },
    { value: num(stats.confident_75), label: 'сигналов с уверенностью > 75 %' },
    { value: seconds(stats.seconds), label: 'время поиска' },
  ];
  // База знаний методологов: сколько сигналов темы подтверждено живым поиском.
  // Счётчик есть только у запросов по темам датасета — там, где база знаний
  // вообще имеет что сказать; на прочих темах ячейки нет.
  const kb = stats.knowledge_base;
  if (kb?.signals) {
    const confirmed = kb.confirmed ?? (kb.in_top ?? 0) + (kb.below_top ?? 0);
    cells.push({
      value: `${confirmed} из ${kb.signals}`,
      label: `сигналов методологов подтверждено (${kb.area ?? 'тема датасета'})`,
      title: KB_NOTE,
    });
  }
  // Гипотезы аналитика: сколько названных моделью технологий подтвердил
  // документами живой поиск. У прогонов без канала (старше 25.09.2026 или с
  // выключенным флажком) ячейки нет.
  const hyp = stats.hypotheses;
  if (hyp?.checked) {
    const confirmed = hyp.confirmed ?? (hyp.in_top ?? 0) + (hyp.below_top ?? 0);
    cells.push({
      value: `${confirmed} из ${hyp.checked}`,
      label: 'гипотез аналитика подтверждено документами',
      title: HYP_NOTE,
    });
  }
  return (
    <div className="stats">
      {cells.map((c) => (
        <div className={'stat' + (c.accent ? ' stat--accent' : '')} key={c.label} title={c.title}>
          <b>{c.value}</b>
          <span>{c.label}</span>
        </div>
      ))}
    </div>
  );
}

function num(v: number | undefined): string {
  if (v === undefined || v === null) return '—';
  return v.toLocaleString('ru-RU');
}
