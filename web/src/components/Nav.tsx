import { Link, NavLink } from 'react-router-dom';
import { MOCK } from '../api';
import { ThemeToggle } from './ThemeToggle';

const linkClass = ({ isActive }: { isActive: boolean }) =>
  'nav__link' + (isActive ? ' nav__link--active' : '');

/** Верхняя навигация. Ссылка на отчёт появляется, когда есть текущий запрос. */
export function Nav({ reportJobId }: { reportJobId?: string | null }) {
  return (
    <nav className="nav">
      <div className="nav__inner">
        <Link to="/" className="nav__brand">
          <b>Слабые сигналы</b>
          <span>поиск зарождающихся технологий по открытым источникам</span>
        </Link>
        <div className="nav__links">
          {MOCK && <span className="nav__mock">демо-режим: данные из web/mock</span>}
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
          <ThemeToggle />
        </div>
      </div>
    </nav>
  );
}
