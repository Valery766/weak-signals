import { Link, NavLink } from 'react-router-dom';
import { MOCK } from '../api';
import { ThemeToggle } from './ThemeToggle';

const linkClass = ({ isActive }: { isActive: boolean }) =>
  'nav__link' + (isActive ? ' nav__link--active' : '');

/**
 * Верхняя навигация. Ссылка на отчёт появляется, когда есть текущий запрос.
 *
 * Три части идут отдельными блоками — знак с названием, ссылки и правый угол
 * с переключателем темы. На узком экране (см. `@media (max-width: 900px)` в
 * styles.css) это позволяет перестроить шапку в два ряда: сверху знак,
 * название и переключатель темы, ссылки переносятся под них. Раньше всё
 * лежало одной строкой фиксированной высоты, и на ширине 820 px и меньше
 * ссылки вылезали за пределы шапки прямо на содержимое страницы.
 */
export function Nav({ reportJobId }: { reportJobId?: string | null }) {
  return (
    <nav className="nav">
      <div className="nav__inner">
        <Link to="/" className="nav__brand">
          <BrandMark />
          <span className="nav__title">
            <b>Слабые сигналы</b>
            <span>поиск зарождающихся технологий по открытым источникам</span>
          </span>
        </Link>
        <div className="nav__links">
          <NavLink to="/" className={linkClass} end>
            Поиск
          </NavLink>
          {reportJobId && (
            <NavLink to={`/report/${reportJobId}`} className={linkClass}>
              Отчёт по запросу
            </NavLink>
          )}
          <NavLink to="/reports" className={linkClass}>
            Архив
          </NavLink>
          <NavLink to="/model" className={linkClass}>
            Модель
          </NavLink>
          <NavLink to="/sources" className={linkClass}>
            Источники
          </NavLink>
        </div>
        <div className="nav__tools">
          {/* На узком экране от пометки остаётся короткое «демо-режим»:
              полная строка не влезала в шапку и тянула страницу вбок. */}
          {MOCK && (
            <span className="nav__mock" title="данные из web/mock, сеть не используется">
              демо-режим<span className="nav__mock-tail">: данные из web/mock</span>
            </span>
          )}
          <ThemeToggle />
        </div>
      </div>
    </nav>
  );
}

/**
 * Знак сервиса в шапке: три точки нарастающей амплитуды — то же, что на иконке
 * сайта. Цвета берутся из переменных темы, поэтому знак одинаково уместен на
 * светлом и тёмном фоне. Чужих логотипов в шапке нет.
 */
function BrandMark() {
  return (
    <svg className="nav__mark" width="28" height="28" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id="nav-mark" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="var(--brand-1)" />
          <stop offset="1" stopColor="var(--accent)" />
        </linearGradient>
      </defs>
      <rect width="32" height="32" rx="8" fill="url(#nav-mark)" />
      <g fill="#ffffff">
        <circle cx="8.5" cy="22.5" r="2" opacity="0.6" />
        <circle cx="16" cy="17.5" r="2.9" opacity="0.8" />
        <circle cx="23.5" cy="11" r="4" />
      </g>
    </svg>
  );
}
