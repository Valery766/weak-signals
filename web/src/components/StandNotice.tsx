import { useEffect, useState } from 'react';
import { getWatchdog } from '../api';
import type { Watchdog } from '../types';

/** Как часто переспрашиваем стенд: страж считает раз в час, чаще незачем. */
const REFRESH_MS = 5 * 60 * 1000;

/**
 * Тонкая строка о состоянии бюджетов источников.
 *
 * Зачем. Страж бюджетов (`tools/stand_budget.py`) раз в час считает остатки и
 * пишет вердикт в лог стенда, а «тревогу» показывает кодом выхода в
 * `systemctl list-timers`. Экспертиза идёт две недели без нас, и 21.09.2026
 * вышло ровно так: юнит был в состоянии failed с 02:12 UTC, и узнали об этом
 * только зайдя по ssh. Вердикт должен быть там, куда смотрят и так.
 *
 * Молчание здесь означает «всё в порядке»: когда все бюджеты живы, строки нет.
 */
export function StandNotice() {
  const [watch, setWatch] = useState<Watchdog | null>(null);

  useEffect(() => {
    let alive = true;
    const ask = () => {
      getWatchdog()
        .then((w) => alive && setWatch(w))
        .catch(() => undefined);
    };
    ask();
    const id = window.setInterval(ask, REFRESH_MS);
    return () => {
      alive = false;
      window.clearInterval(id);
    };
  }, []);

  const alarms = watch?.тревоги ?? [];
  if (alarms.length === 0) return null;

  return (
    <div className="stand-notice" role="status">
      <b>{watch?.итог === 'ТРЕВОГА' ? 'Бюджеты источников' : 'Состояние источников'}:</b>{' '}
      {alarms.join('; ')}
      {watch?.проверено && <span className="stand-notice__when"> · проверено {watch.проверено}</span>}
    </div>
  );
}
