// Опрос задачи: POST /api/query → GET /api/job/{id} раз в 1,5 с.

import { useCallback, useEffect, useRef, useState } from 'react';
import { getJob, postQuery } from './api';
import type { Job, QueryResult } from './types';
import { loadLast, saveLast } from './session';

export const POLL_MS = 1500;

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
};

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

  const stop = useCallback(() => {
    if (timer.current !== null) {
      window.clearTimeout(timer.current);
      timer.current = null;
    }
  }, []);

  useEffect(() => stop, [stop]);

  const poll = useCallback(
    (jobId: string, query: string) => {
      const tick = async () => {
        try {
          const job: Job = await getJob(jobId, query);
          if (job.status === 'done' && job.result) {
            setState({
              jobId,
              query,
              status: 'done',
              stage: 'готово',
              log: job.log ?? [],
              result: job.result,
              error: null,
              queuePosition: null,
            });
            saveLast({ jobId, query, savedAt: Date.now(), result: job.result });
            return;
          }
          if (job.status === 'error') {
            setState((s) => ({ ...s, status: 'error', error: job.error ?? 'неизвестная ошибка', log: job.log ?? s.log }));
            return;
          }
          // Задание может ждать в очереди: показываем позицию, а не «идёт поиск».
          const queued = job.status === 'queued';
          setState((s) => ({
            ...s,
            status: queued ? 'queued' : 'running',
            stage: job.stage ?? s.stage,
            log: job.log ?? s.log,
            queuePosition: queued ? job.queue_position ?? null : null,
          }));
          timer.current = window.setTimeout(tick, POLL_MS);
        } catch (e) {
          setState((s) => ({ ...s, status: 'error', error: (e as Error).message }));
        }
      };
      void tick();
    },
    [],
  );

  const start = useCallback(
    async (text: string) => {
      stop();
      setState({ ...EMPTY, query: text, status: 'running', stage: 'запуск задачи' });
      try {
        const jobId = await postQuery(text);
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
    setState(EMPTY);
  }, [stop]);

  return { state, start, reset };
}
