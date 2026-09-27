import { Link } from 'react-router-dom';
import { REPO_URL, TEAM } from '../config';

/**
 * Футер сервиса: кто сделал, по какой задаче и на чём это работает.
 *
 * Он строгий и одинаковый на всех страницах, потому что отвечает на вопрос,
 * который иначе задают вслух: «а это вообще чьё?». В печатной версии отчёта
 * футера нет – там свой колонтитул с адресом отчёта и номером задания.
 */
export function SiteFooter() {
  return (
    <footer className="site-footer no-print">
      <div className="site-footer__inner">
        <p className="site-footer__line">
          Разработано командой {TEAM} · Задача Газпромбанк.Тех, хакатон «Лидеры цифровой
          трансформации» 2026 · Открытые источники, живой поиск
        </p>
        <nav className="site-footer__links" aria-label="Документация решения">
          <Link to="/model">Методология</Link>
          <span className="site-footer__sep" aria-hidden="true">
            ·
          </span>
          <Link to="/sources">Источники</Link>
          <span className="site-footer__sep" aria-hidden="true">
            ·
          </span>
          <a href={REPO_URL} target="_blank" rel="noreferrer">
            Репозиторий
          </a>
        </nav>
      </div>
    </footer>
  );
}
