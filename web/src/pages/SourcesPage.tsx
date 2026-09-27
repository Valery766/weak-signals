import { useEffect, useMemo, useState } from 'react';
import { getSources } from '../api';
import { TrustBadge } from '../components/TrustBadge';
import { TRUST_HINTS, TRUST_LABELS } from '../format';
import type { SourceInfo } from '../types';

/** Страница источников: что опрашивает сервис и с каким уровнем доверия. */
export function SourcesPage() {
  const [items, setItems] = useState<SourceInfo[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    getSources()
      .then((d) => alive && setItems(d.sources ?? []))
      .catch((e: Error) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, []);

  const sorted = useMemo(
    () => (items ? [...items].sort((a, b) => a.trust_level - b.trust_level || a.name.localeCompare(b.name, 'ru')) : null),
    [items],
  );

  if (error) {
    return (
      <div className="page page--narrow">
        <div className="error-box" style={{ marginTop: 30 }}>
          <b>Не удалось получить список источников</b>
          <code>{error}</code>
        </div>
      </div>
    );
  }
  if (!sorted) return <div className="page page--narrow"><p className="loading">Загружаем источники…</p></div>;

  return (
    <div className="page page--narrow">
      <section className="hero">
        <h1>Источники</h1>
        <p className="hero__lead">
          Кандидат участвует в ранжировании, если у него не менее двух документов, из них хотя бы один
          уровня 1–2, либо не менее трёх документов уровней 3–4. Источники уровня 4 никогда не служат
          единственным основанием.
        </p>
      </section>

      <div className="table-wrap">
        <table className="grid">
          <thead>
            <tr>
              <th>Источник</th>
              <th>Ключ</th>
              <th>Тип документов</th>
              <th>Уровень доверия</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((s) => (
              <tr key={s.key}>
                <td style={{ fontWeight: 600 }}>{s.name}</td>
                <td style={{ fontFamily: 'var(--mono)', fontSize: 12.5 }} className="muted">
                  {s.key}
                </td>
                <td>{s.type}</td>
                <td>
                  <TrustBadge level={s.trust_level} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="section-title">
        <h2>Уровни доверия</h2>
      </div>
      <ul className="legend">
        {[1, 2, 3, 4].map((level) => (
          <li key={level}>
            <TrustBadge level={level} /> – {TRUST_LABELS[level]}. {TRUST_HINTS[level]}
          </li>
        ))}
      </ul>
    </div>
  );
}
