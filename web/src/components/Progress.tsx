import { useEffect, useState } from 'react';

/**
 * Доли прогона по шагам конвейера – запасной счёт на случай, если сервер долю
 * не прислал (стенд со старой сборкой API). Ключи здесь – НАЧАЛА настоящих
 * строк прогресса, которые пишет конвейер, а не их описания из PIPELINE_STAGES:
 * те написаны для мок-режима и с живыми строками не совпадают ни одной буквой,
 * так что поиск по ним всегда промахивался и полоса стояла на нуле.
 *
 * Главный счёт – серверный (app.PIPELINE_MARKS): там те же доли, измеренные по
 * шести холодным прогонам. Здесь список нарочно короче и грубее – он нужен
 * только чтобы полоса жила, пока стенд не обновлён.
 */
const STAGE_MARKS: [string, number][] = [
  ['разбираю запрос', 0.0],
  ['область:', 0.03],
  ['собираю свежие документы', 0.04],
  ['собрано документов', 0.16],
  ['извлекаю названия технологий', 0.17],
  ['кандидатов:', 0.22],
  ['собираю подтверждения и считаю признаки', 0.23],
  // Самый долгий шаг – 73 % прогона. Конвейер идёт по нему в два потока и
  // пишет два ряда строк со счётчиком; обе ведут по одному списку кандидатов.
  ['признаки:', 0.23],
  ['подтверждения:', 0.23],
  ['проверяю терминность названий', 0.94],
  ['позиций в топ', 0.96],
  ['пишу карточки', 0.96],
  ['готово', 1.0],
];

/** Доля пройденного по строке прогресса: 0…1. Считается по шагу, а не по длине лога. */
export function fractionFromStage(stage: string, log: string[]): number {
  const lines = [...log, stage].filter(Boolean).map((s) => s.trim().toLowerCase());
  let best = 0;
  for (const text of lines) {
    const at = STAGE_MARKS.findIndex(([mark]) => text.startsWith(mark));
    if (at < 0) continue;
    const base = STAGE_MARKS[at][1];
    // Конец участка – ближайшая метка строго правее: у шага признаков меток
    // две с одной долей, и «следующая по списку» дала бы нулевой участок.
    const next = STAGE_MARKS.slice(at + 1).find(([, v]) => v > base);
    let done = base;
    const counter = text.match(/(\d+)\s*\/\s*(\d+)/);
    if (counter && next) {
      const [a, b] = [Number(counter[1]), Number(counter[2])];
      if (b > 0) done += (next[1] - base) * Math.min(1, Math.max(0, a / b));
    }
    if (done > best) best = done;
  }
  return Math.min(1, best);
}

/**
 * Сколько минут ожидания считать на одно место в очереди. Живой расчёт идёт
 * 12–18 минут (глубокий режим – умолчание сервиса); второй одновременный прогон
 * получает бюджеты ×1 и идёт быстрее. Пятнадцать – честная середина: оценка
 * «≈ N × 15 мин» не обещает меньше, чем бывает, и не пугает пределом в 20.
 */
const WAIT_PER_JOB_MIN = 15;

/** Оценка ожидания в очереди, минут: место × типичная длительность прогона. */
export function queueWaitMinutes(position: number): number {
  return Math.max(1, position) * WAIT_PER_JOB_MIN;
}

/** Индикатор живого поиска: текущий шаг, доля пройденного и разворачиваемый лог. */
export function Progress({
  stage,
  log,
  deep = true,
  queuePosition = null,
  progress = null,
  retry = null,
  note = null,
}: {
  stage: string;
  log: string[];
  /**
   * Глубокий ли это прогон. От него зависит обещанное время ожидания: у
   * глубокого – 12–18 минут, самое большее 20; у обычного (явное deep=false
   * через API) – 4–9. С 25.09.2026 глубокий режим – умолчание сервиса, поэтому
   * и здесь умолчание – true; интерфейс режим не выбирает.
   */
  deep?: boolean;
  /** Если задание ещё ждёт свободного воркера – его место в очереди. */
  queuePosition?: number | null;
  /** Доля пройденного от сервера, 0…1. null – считаем сами по шагу. */
  progress?: number | null;
  /** Опрос не прошёл, но мы повторяем: что именно не вышло и какая попытка. */
  retry?: { message: string; attempt: number } | null;
  /** Пояснение к ожиданию, например «время вышло, расчёт продолжается». */
  note?: string | null;
}) {
  const [openLog, setOpenLog] = useState(false);
  const [elapsed, setElapsed] = useState(0);

  useEffect(() => {
    const started = Date.now();
    const id = window.setInterval(() => setElapsed(Math.round((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(id);
  }, []);

  // Долю считает сервер – по кандидатам и этапам конвейера. Своя оценка
  // остаётся запасной: стенд может её не прислать, и полоса обязана жить.
  const share = typeof progress === 'number' && progress >= 0 ? progress : fractionFromStage(stage, log);
  const width = Math.max(2, Math.min(99, Math.round(share * 100)));
  const waiting = queuePosition !== null && queuePosition > 0;

  return (
    <div className="progress">
      <div className="progress__head">
        <i className="progress__dot" />
        <span className="progress__stage">
          {waiting
            ? `в очереди: ${queuePosition}-й · ожидание ≈ ${queueWaitMinutes(queuePosition)} мин`
            : stage || 'идёт поиск'}
        </span>
        <span className="progress__meta">
          {width} % · {elapsed} с
        </span>
      </div>
      <div className="progress__bar">
        <i style={{ width: `${width}%` }} />
      </div>
      {note && <p className="progress__note progress__note--wait">{note}</p>}
      {retry && (
        <p className="progress__note progress__note--retry">
          Стенд не ответил на опрос состояния ({retry.message}). Повторяем, попытка {retry.attempt} –
          расчёт при этом идёт, закрывать страницу не нужно.
        </p>
      )}
      <p className="progress__note">
        {waiting
          ? `Сервис уже считает другие запросы: перед вами ${queuePosition}. Каждый живой расчёт идёт до ` +
            `20 минут, поэтому ждать примерно ${queueWaitMinutes(queuePosition)} минут, потом начнётся ваш – ` +
            'страницу можно не обновлять, задание стартует само.'
          : 'Сервис опрашивает открытые источники в реальном времени: публикации и препринты, патенты, ' +
            'новостные ленты, репозитории и стартапы. ' +
            (deep
              ? 'Живой поиск занимает 12–18 минут, самое большее 20'
              : 'Обычный поиск занимает 4–9 минут') +
            ' – страницу можно не обновлять.'}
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
