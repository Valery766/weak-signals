import { useState } from 'react';
import { applyTheme, currentTheme, type Theme } from '../theme';

/**
 * Переключатель темы в шапке. Одна кнопка на два состояния: в светлой теме
 * на ней луна («перейти в тёмную»), в тёмной – солнце. Значки нарисованы
 * здесь же, чтобы не тянуть шрифт иконок ради двух символов.
 */
export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>(() => currentTheme());

  const switchTo = theme === 'dark' ? 'light' : 'dark';
  const title = switchTo === 'dark' ? 'Тёмная тема' : 'Светлая тема';

  return (
    <button
      type="button"
      className="theme-toggle"
      onClick={() => {
        applyTheme(switchTo);
        setTheme(switchTo);
      }}
      title={title}
      aria-label={title}
    >
      {theme === 'dark' ? <SunIcon /> : <MoonIcon />}
    </button>
  );
}

function MoonIcon() {
  return (
    <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true" focusable="false">
      <path
        d="M16.3 12.6A7 7 0 0 1 7.4 3.7a7 7 0 1 0 8.9 8.9Z"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function SunIcon() {
  return (
    <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true" focusable="false">
      <circle cx="10" cy="10" r="3.6" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <g stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
        <path d="M10 1.8v2.1M10 16.1v2.1M1.8 10h2.1M16.1 10h2.1" />
        <path d="M4.2 4.2l1.5 1.5M14.3 14.3l1.5 1.5M15.8 4.2l-1.5 1.5M5.7 14.3l-1.5 1.5" />
      </g>
    </svg>
  );
}
