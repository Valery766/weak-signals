import { useEffect, useState } from 'react';
import { getModel } from '../api';
import { Markdown } from '../components/Markdown';
import { percent } from '../format';
import type { ModelInfo } from '../types';

/** Страница модели этапа 1: порог, коэффициенты и отчёт о качестве. */
export function ModelPage() {
  const [data, setData] = useState<ModelInfo | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    getModel()
      .then((d) => alive && setData(d))
      .catch((e: Error) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, []);

  if (error) {
    return (
      <div className="page page--narrow">
        <div className="error-box" style={{ marginTop: 30 }}>
          <b>Не удалось получить описание модели</b>
          <code>{error}</code>
        </div>
      </div>
    );
  }
  if (!data) return <div className="page page--narrow"><p className="loading">Загружаем модель…</p></div>;

  const max = Math.max(...data.coefficients.map((c) => Math.abs(c.coef)), 0.01);

  return (
    <div className="page page--narrow">
      <section className="hero">
        <h1>Модель этапа 1</h1>
        <p className="hero__lead">
          Логистическая регрессия на стандартизованных признаках открытых источников. Вклад признака
          в конкретный вердикт равен коэффициенту, умноженному на стандартизованное значение, — поэтому
          объяснение в карточке сигнала точное, а не приближённое.
        </p>
        <div className="modelbar">
          <div className="modelbar__head">
            <span>
              Порог решения: <b>{data.threshold?.toFixed(2)}</b> ({percent(data.threshold, 0)})
            </span>
            <span className="modelbar__sep">·</span>
            <span className="muted">
              кандидат считается слабым сигналом, если вероятность выше порога
            </span>
          </div>
        </div>
      </section>

      <div className="section-title">
        <h2>Коэффициенты</h2>
        <span>{data.coefficients.length} признаков, по убыванию влияния</span>
      </div>
      <div className="table-wrap">
        <table className="grid">
          <thead>
            <tr>
              <th>Признак</th>
              <th>Что он означает</th>
              <th className="num">Коэффициент</th>
              <th>Направление</th>
            </tr>
          </thead>
          <tbody>
            {data.coefficients.map((c) => {
              const positive = c.coef >= 0;
              const width = `${(Math.abs(c.coef) / max) * 50}%`;
              return (
                <tr key={c.feature}>
                  <td style={{ fontFamily: 'var(--mono)', fontSize: 12.5 }}>{c.feature}</td>
                  <td>{c.ru ?? '—'}</td>
                  <td className="num" style={{ color: positive ? 'var(--accent)' : 'var(--neg)' }}>
                    {positive ? '+' : '−'}
                    {Math.abs(c.coef).toFixed(2)}
                  </td>
                  <td>
                    <div className="coef-bar">
                      <i
                        className={`pred__bar pred__bar--${positive ? 'pos' : 'neg'}`}
                        style={{ width }}
                      />
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="pred__legend">
        Синий коэффициент повышает вероятность отнесения к слабым сигналам, красный — понижает.
      </p>

      {data.report_md && (
        <>
          <div className="section-title">
            <h2>Отчёт о качестве</h2>
            <span>docs/model-report.md</span>
          </div>
          <Markdown text={data.report_md} />
        </>
      )}
    </div>
  );
}
