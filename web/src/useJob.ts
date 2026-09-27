// Опрос задачи: POST /api/query → GET /api/job/{id} раз в 1,5 с.
//
// Опрос обязан переживать единичный сбой. Сеанс жюри длится 5–20 минут, и за
// это время между браузером и стендом успевает случиться всякое: 502 от nginx
// в момент пересоздания контейнера api (такое уже было в логах стенда
// 21.09.2026), перезапуск от сторожа здоровья, обрыв связи у самого жюри.
// Раньше любой такой сбой переводил интерфейс в «ошибка» насовсем – хотя
// задание на сервере было живо и через минуту заканчивалось успехом, а
// вернуться к нему было нечем: ссылка на отчёт рисовалась только рядом с
// готовым результатом. Поэтому здесь: счётчик ПОДРЯД идущих сбоев, пауза
// между повторами, отказ только после MAX_POLL_FAILS, и job_id в состоянии
// ошибки – чтобы страница показала ссылку на отчёт.

import { useCallback, useEffect, useRef, useState } from 'react';
import { getJob, postQuery, type QueryOptions } from './api';
import type { Job, QueryResult } from './types';
import { loadLast, saveLast } from './session';

export const POLL_MS = 1500;
/** Пауза после неудачного опроса: дольше обычной, чтобы не долбить упавший стенд. */
export const RETRY_MS = 3000;
/** Сколько сбоев подряд терпим: 10 попыток – это около 30 секунд недоступности. */
export const MAX_POLL_FAILS = 10;
/**
 * Сколько ещё ждём результат после того, как сервер сообщил «предел времени
 * вышел, расчёт продолжается в фоне». Замер 21.09.2026: брошенный прогон
 * доходил до конца через минуты после таймаута, и результат терялся только
 * потому, что вкладка переставала спрашивать.
 */
export const BACKGROUND_MAX_MS = 20 * 60 * 1000;

export interface JobState {
  jobId: string | null;
  query: string;
  status: 'idle' | 'queued' | 'running' | 'done' | 'error';
  stage: string;
  log: string[];
  result: QueryResult | null;
  error: string | null;
  /** Позиция в очереди, пока задание не взято воркером. */
  queuePosition: number | null;
  /** Доля пройденного, 0…1, как её считает сервер. null – сервер не сказал. */
  progress: number | null;
  /** Сбой опроса, который мы повторяем: текст и сколько раз подряд не вышло. */
  retry: { message: string; attempt: number } | null;
  /** Пояснение к ожиданию: «время вышло, расчёт продолжается». */
  note: string | null;
}

const EMPTY: JobState = {
  jobId: null,
  query: '',
  status: 'idle',
  stage: '',
  log: [],
  result: null,
  error: null,
  queuePosition: null,
  progress: null,
  retry: null,
  note: null,
};

/** Сервер сообщил, что предел времени вышел, но расчёт продолжается. */
function keepsCalculating(job: Job): boolean {
  if (job['продолжается_в_фоне']) return true;
  // Совместимость со стендом, который ещё не знает про это поле: текст ошибки
  // по таймауту сервис пишет сам и всегда одинаково.
  return typeof job.error === 'string' && job.error.includes('Расчёт продолжается');
}

/** Состояние поиска: запуск, опрос, восстановление из sessionStorage. */
export function useJob() {
  const [state, setState] = useState<JobState>(() => {
    const saved = loadLast();
    if (saved?.result) {
      return { ...EMPTY, jobId: saved.jobId, query: saved.query, status: 'done', result: saved.result };
    }
    return EMPTY;
  });
  const timer = useRef<number | null>(null);
  const fails = useRef(0);
  const backgroundSince = useRef<number | null>(null);

  const stop = useCallback(() => {
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
  }, []);

  useEffect(() => stop, [stop]);

  const poll = useCallback(
    (jobId: string, query: string) => {
      const again = (ms: number, tick: () => void) => {
        timer.current = window.setTimeout(tick, ms);
      };
      const tick = async () => {
        try {
          const job: Job = await getJob(jobId, query);
          fails.current = 0;
          if (job.status === 'done' && job.result) {
            backgroundSince.current = null;
            setState({
              ...EMPTY,
              jobId,
              query,
              status: 'done',
              stage: 'готово',
              log: job.log ?? [],
              result: job.result,
              progress: 1,
            });
            saveLast({ jobId, query, savedAt: Date.now(), result: job.result });
            return;
          }
          if (job.status === 'error') {
            // Предел времени вышел, но прогон жив: продолжаем спрашивать –
            // результат обычно доезжает через минуты. Сдаёмся по своему
            // пределу, чтобы вкладка не опрашивала стенд вечно.
            if (keepsCalculating(job)) {
              const since = backgroundSince.current ?? Date.now();
              backgroundSince.current = since;
              if (Date.now() - since < BACKGROUND_MAX_MS) {
                setState((s) => ({
                  ...s,
                  status: 'running',
                  stage: job.stage ?? s.stage,
                  log: job.log ?? s.log,
                  progress: job.progress ?? s.progress,
                  queuePosition: null,
                  retry: null,
                  note: 'отведённое время вышло, но расчёт продолжается – ждём результат',
                }));
                again(POLL_MS * 2, tick);
                return;
              }
            }
            backgroundSince.current = null;
            setState((s) => ({
              ...s,
              status: 'error',
              error: job.error ?? 'неизвестная ошибка',
              log: job.log ?? s.log,
              retry: null,
              note: null,
            }));
            return;
          }
          // Задание может ждать в очереди: показываем позицию, а не «идёт поиск».
          const queued = job.status === 'queued';
          setState((s) => ({
            ...s,
            status: queued ? 'queued' : 'running',
            stage: job.stage ?? s.stage,
            log: job.log ?? s.log,
            progress: job.progress ?? s.progress,
            queuePosition: queued ? job.queue_position ?? null : null,
            retry: null,
          }));
          again(POLL_MS, tick);
        } catch (e) {
          // Сбой опроса – не сбой задания. Считаем подряд идущие неудачи и
          // повторяем; сдаёмся только когда стенд не отвечает совсем.
          fails.current += 1;
          const message = (e as Error).message;
          if (fails.current >= MAX_POLL_FAILS) {
            setState((s) => ({
              ...s,
              status: 'error',
              error: `не удалось получить состояние задания (${fails.current} попыток подряд): ${message}`,
              retry: null,
              note: null,
            }));
            return;
          }
          setState((s) => ({ ...s, retry: { message, attempt: fails.current } }));
          again(RETRY_MS, tick);
        }
      };
      void tick();
    },
    [],
  );

  const start = useCallback(
    async (text: string, options: QueryOptions = {}) => {
      stop();
      fails.current = 0;
      backgroundSince.current = null;
      setState({ ...EMPTY, query: text, status: 'running', stage: 'запуск задачи' });
      try {
        const jobId = await postQuery(text, 15, options);
        setState((s) => ({ ...s, jobId }));
        saveLast({ jobId, query: text, savedAt: Date.now(), result: null });
        poll(jobId, text);
      } catch (e) {
        setState((s) => ({ ...s, status: 'error', error: (e as Error).message }));
      }
    },
    [poll, stop],
  );

  const reset = useCallback(() => {
    stop();
    fails.current = 0;
    backgroundSince.current = null;
    setState(EMPTY);
  }, [stop]);

  return { state, start, reset };
}
