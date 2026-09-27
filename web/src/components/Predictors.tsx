import type { Predictor } from '../types';

/**
 * Ключевые предикторы: вклад признака в вердикт модели.
 * Полоска идёт от центра: вправо – положительный вклад, влево – отрицательный.
 */
export function Predictors({ items, limit = 8 }: { items?: Predictor[]; limit?: number }) {
  if (!items || items.length === 0) return <p className="muted">предикторы не переданы</p>;
  const shown = items.slice(0, limit);
  const max = Math.max(...shown.map((p) => Math.abs(p.contribution)), 0.01);

  return (
    <div>
      {shown.map((p) => {
        const width = `${(Math.abs(p.contribution) / max) * 50}%`;
        const positive = p.contribution >= 0;
        return (
          <div className="pred" key={p.feature + p.ru}>
            <div className="pred__name" title={p.feature}>
              {p.ru || p.feature}
            </div>
            <div className="pred__value">{fmt(p.value)}</div>
            <div className="pred__track">
              <i
                className={`pred__bar pred__bar--${positive ? 'pos' : 'neg'}`}
                style={{ width }}
              />
            </div>
            <div className={`pred__num pred__num--${positive ? 'pos' : 'neg'}`}>
              {positive ? '+' : '−'}
              {Math.abs(p.contribution).toFixed(2)}
            </div>
          </div>
        );
      })}
      <p className="pred__legend">
        Признак · значение · вклад в вердикт. Синий вклад повышает вероятность «слабый сигнал»,
        красный – понижает (коэффициент × стандартизованное значение признака).
      </p>
    </div>
  );
}

function fmt(v: number): string {
  if (Number.isInteger(v)) return String(v);
  return v.toFixed(2);
}
