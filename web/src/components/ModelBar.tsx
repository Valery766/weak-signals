import { useState } from 'react';
import { ruNumber } from '../format';
import { displayText } from '../typography';
import type { ClassifierInfo, ModelLogEntry } from '../types';

/**
 * Плашка «Модель: …» с раскрывающимся логом вызовов LLM. Рядом – классификатор,
 * которым считались кандидаты этого запроса: жюри должно видеть не только
 * генеративную модель карточек, но и модель, принявшую решение.
 */
export function ModelBar({
  model,
  log,
  classifier,
}: {
  model?: string;
  log?: ModelLogEntry[];
  classifier?: ClassifierInfo;
}) {
  const [open, setOpen] = useState(false);
  const entries = log ?? [];
  const tokensIn = entries.reduce((s, e) => s + (e.tokens_in ?? 0), 0);
  const tokensOut = entries.reduce((s, e) => s + (e.tokens_out ?? 0), 0);
  const ms = entries.reduce((s, e) => s + (e.latency_ms ?? 0), 0);

  return (
    <div className="modelbar">
      <div className="modelbar__head">
        <span>
          Модель карточек: <b>{model || 'не указана'}</b>
        </span>
        {entries.length > 0 && (
          <>
            <span className="modelbar__sep">·</span>
            <span className="muted">
              {entries.length} {plural(entries.length, 'вызов', 'вызова', 'вызовов')}, токенов{' '}
              {tokensIn.toLocaleString('ru-RU')} → {tokensOut.toLocaleString('ru-RU')},{' '}
              {/* Секунды – по-русски, через запятую: строку читает жюри. */}
              {ruNumber(ms / 1000, 1)} с
            </span>
            <button className="disclosure" onClick={() => setOpen(!open)}>
              {open ? 'скрыть лог модели' : 'показать лог модели'}
            </button>
          </>
        )}
      </div>
      {classifier?.name && (
        <div className="modelbar__head" style={{ marginTop: 6 }}>
          <span>
            Кандидатов классифицировал: <b>{displayText(classifier.name)}</b>
          </span>
          {classifier.threshold !== undefined && (
            <>
              <span className="modelbar__sep">·</span>
              <span className="muted">порог {ruNumber(classifier.threshold)}</span>
            </>
          )}
          {classifier.scored !== undefined && (
            <>
              <span className="modelbar__sep">·</span>
              <span className="muted">
                оценено кандидатов: {classifier.scored}
                {classifier.labelled_signal !== undefined && `, из них слабый сигнал: ${classifier.labelled_signal}`}
              </span>
            </>
          )}
          {classifier.fallback && <span className="tag-bad">откат: рабочей модели не было</span>}
          {classifier.file && (
            <>
              <span className="modelbar__sep">·</span>
              <span className="muted" style={{ fontFamily: 'var(--mono)', fontSize: 12 }}>{classifier.file}</span>
            </>
          )}
        </div>
      )}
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
                  <td>{displayText(e.step)}</td>
                  <td className="muted">{e.model ?? '–'}</td>
                  <td className="num">{e.tokens_in ?? '–'}</td>
                  <td className="num">{e.tokens_out ?? '–'}</td>
                  <td className="num">{e.latency_ms ?? '–'}</td>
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
