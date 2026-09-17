import { useEffect, useState } from 'react';
import { PIPELINE_STAGES } from '../api';

/** Индикатор живого поиска: текущий шаг, доля пройденного и разворачиваемый лог. */
export function Progress({
  stage,
  log,
  queuePosition = null,
}: {
  stage: string;
  log: string[];
  /** Если задание ещё ждёт свободного воркера — его место в очереди. */
  queuePosition?: number | null;
}) {
  const [openLog, setOpenLog] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const started = Date.now();
    const id = window.setInterval(() => setElapsed(Math.round((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(id);
  }, []);

  // Прогресс оцениваем по числу пройденных шагов; если шагов больше ожидаемого,
  // упираемся в 95 % и продолжаем показывать текущий шаг текстом.
  const done = Math.max(log.length, 1);
  const width = Math.min(95, (done / PIPELINE_STAGES.length) * 100);
  const waiting = queuePosition !== null && queuePosition > 0;

  return (
    <div className="progress">
      <div className="progress__head">
        <i className="progress__dot" />
        <span className="progress__stage">
          {waiting ? `в очереди: ${queuePosition}-й` : stage || 'идёт поиск'}
        </span>
        <span className="progress__meta">
          шаг {done} · {elapsed} с
        </span>
      </div>
      <div className="progress__bar">
        <i style={{ width: `${width}%` }} />
      </div>
      <p className="progress__note">
        {waiting
          ? 'Сервис уже считает другие запросы. Ваш стартует, как только освободится место — страницу можно не обновлять.'
          : 'Сервис опрашивает открытые источники в реальном времени: публикации и препринты, патенты, новостные ленты, репозитории и стартапы. Поиск занимает 1–3 минуты — страницу можно не обновлять.'}
      </p>
      <div className="progress__log">
        <button className="disclosure" onClick={() => setOpenLog(!openLog)}>
          {openLog ? 'скрыть лог шагов' : `показать лог шагов (${log.length})`}
        </button>
        {openLog && (
          <ol>
            {log.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ol>
        )}
      </div>
    </div>
  );
}
