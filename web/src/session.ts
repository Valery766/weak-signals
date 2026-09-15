// Последний запрос держим в sessionStorage, чтобы переходы между
// страницами («Модель», «Источники», отчёт) не теряли результаты.

import type { QueryResult } from './types';

const KEY = 'weak-signals:last';

export interface SavedQuery {
  jobId: string;
  query: string;
  savedAt: number;
  result: QueryResult | null;
}

export function saveLast(value: SavedQuery): void {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(value));
  } catch {
    // приватный режим браузера — просто работаем без восстановления
  }
}

export function loadLast(): SavedQuery | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as SavedQuery) : null;
  } catch {
    return null;
  }
}

export function clearLast(): void {
  try {
    sessionStorage.removeItem(KEY);
  } catch {
    /* пусто */
  }
}
