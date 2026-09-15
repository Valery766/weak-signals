import { useState } from 'react';
import type { ModelLogEntry } from '../types';

/** Плашка «Модель: …» с раскрывающимся логом вызовов LLM. */
export function ModelBar({ model, log }: { model?: string; log?: ModelLogEntry[] }) {
  const [open, setOpen] = useState(false);
  const entries = log ?? [];
  const tokensIn = entries.reduce((s, e) => s + (e.tokens_in ?? 0), 0);
  const tokensOut = entries.reduce((s, e) => s + (e.tokens_out ?? 0), 0);
  const ms = entries.reduce((s, e) => s + (e.latency_ms ?? 0), 0);

  return (
    <div className="modelbar">
      <div className="modelbar__head">
        <span>
          Модель: <b>{model || 'не указана'}</b>
        </span>
        {entries.length > 0 && (
          <>
            <span className="modelbar__sep">·</span>
            <span className="muted">
              {entries.length} {plural(entries.length, 'вызов', 'вызова', 'вызовов')}, токенов{' '}
              {tokensIn.toLocaleString('ru-RU')} → {tokensOut.toLocaleString('ru-RU')}, {(ms / 1000).toFixed(1)} с
            </span>
            <button className="disclosure" onClick={() => setOpen(!open)}>
              {open ? 'скрыть лог модели' : 'показать лог модели'}
            </button>
          </>
        )}
      </div>
      {open && entries.length > 0 && (
        <div className="table-wrap" style={{ marginTop: 10 }}>
          <table className="grid">
            <thead>
              <tr>
                <th>Шаг</th>
                <th>Модель</th>
                <th className="num">Токенов на входе</th>
                <th className="num">Токенов на выходе</th>
                <th className="num">Время, мс</th>
              </tr>
            </thead>
            <tbody>
              {entries.map((e, i) => (
                <tr key={e.step + i}>
                  <td>{e.step}</td>
                  <td className="muted">{e.model ?? '—'}</td>
                  <td className="num">{e.tokens_in ?? '—'}</td>
                  <td className="num">{e.tokens_out ?? '—'}</td>
                  <td className="num">{e.latency_ms ?? '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function plural(n: number, one: string, few: string, many: string): string {
  const mod10 = n % 10;
  const mod100 = n % 100;
  if (mod10 === 1 && mod100 !== 11) return one;
  if (mod10 >= 2 && mod10 <= 4 && (mod100 < 12 || mod100 > 14)) return few;
  return many;
}
