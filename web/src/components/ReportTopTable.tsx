import { percent } from '../format';
import { OriginBadge } from './Origin';
import type { Trend } from '../types';

/**
 * Сводная таблица ТОП в начале отчёта: одна строка на сигнал.
 *
 * Жюри читает документ сверху вниз и должно увидеть весь ТОП на одном развороте —
 * с баллом и стадией, как требует ТЗ. Номер строки кликабелен: на экране это
 * якорь к разделу сигнала, на печати — просто номер раздела ниже по тексту.
 */
export function ReportTopTable({ trends }: { trends: Trend[] }) {
  if (trends.length === 0) return <p className="muted">ни один кандидат не прошёл отбор</p>;
  return (
    <div className="table-wrap">
      <table className="grid grid--top">
        <thead>
          <tr>
            <th className="num">№</th>
            <th>Технология</th>
            <th className="num">Балл</th>
            <th>Стадия</th>
            <th>Тренд</th>
            <th className="num">Вероятность</th>
            <th className="num">Док.</th>
            <th className="num">Типов</th>
          </tr>
        </thead>
        <tbody>
          {trends.map((t, i) => (
            <tr key={`${t.rank}-${t.name_en}`}>
              <td className="num">
                <a href={`#signal-${i + 1}`}>{i + 1}</a>
              </td>
              <td>
                <div className="top__name">
                  {t.name_ru}
                  <OriginBadge row={t} short />
                </div>
                <div className="card__name-en">{t.name_en}</div>
              </td>
              <td className="num">
                <b>{t.score}</b> / 7
              </td>
              <td>{t.stage_ru ?? '—'}</td>
              <td>{t.trend_ru ?? '—'}</td>
              <td className="num">{percent(t.probability)}</td>
              <td className="num">{t.documents?.length ?? 0}</td>
              <td className="num">{t.evidence_kinds ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
