// Светлая и тёмная темы. Выбор делает человек и только человек: системную
// настройку (prefers-color-scheme) не слушаем намеренно – отчёт показывают с
// чужого ноутбука, и тема не должна меняться сама посреди показа. Выбранное
// помнит браузер, умолчание – светлая.

export type Theme = 'light' | 'dark';

const KEY = 'weak-signals:theme';

/** Что выбрано сейчас. Читаем с <html>: туда тему ставит скрипт в index.html. */
export function currentTheme(): Theme {
  const set = document.documentElement.getAttribute('data-theme');
  if (set === 'dark' || set === 'light') return set;
  return storedTheme();
}

function storedTheme(): Theme {
  try {
    return localStorage.getItem(KEY) === 'dark' ? 'dark' : 'light';
  } catch {
    // приватный режим браузера – просто работаем в светлой теме
    return 'light';
  }
}

/** Применить тему к странице и запомнить выбор. */
export function applyTheme(theme: Theme): void {
  document.documentElement.setAttribute('data-theme', theme);
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    /* пусто: тема доживёт до конца сеанса и без хранилища */
  }
}
