// Доступ к REST API. При VITE_MOCK=1 сеть не используется вовсе:
// данные берутся из web/mock/*.json, а прогресс имитируется по шагам.

import type { Job, JobSummary, ModelInfo, QueryResult, SourcesInfo, Watchdog } from './types';
import { displayData, displayError, displayText } from './typography';

export const MOCK = import.meta.env.VITE_MOCK === '1';

/** Шаги, которые сервис проходит по запросу (для индикатора и мок-режима). */
export const PIPELINE_STAGES: string[] = [
  'разбор запроса моделью: область и английские поисковые термины',
  'поиск публикаций: OpenAlex, Crossref',
  'поиск препринтов: arXiv',
  'поиск патентов: EPO',
  'новости: 45 RSS-лент и архив TechCrunch',
  'код и продукты: GitHub, Hugging Face, Y Combinator',
  'извлечение названий технологий из найденных документов',
  'расчёт признаков по источникам',
  'классификация: логистическая регрессия, вероятность и предикторы',
  'скоринг: стадия + тренд, отсев зрелых и хайпа',
  'карточки сигналов: Qwen3.6-35B по найденным документам',
];

async function asError(r: Response): Promise<Error> {
  let text = displayText(`${r.status} ${r.statusText}`);
  try {
    const body = await r.json();
    if (body?.detail) text = displayError(body.detail);
  } catch {
    /* тело не JSON – оставляем код статуса */
  }
  return new Error(text);
}

// --- мок-режим ---------------------------------------------------------------

interface MockJob {
  started: number;
  query: string;
}

const mockJobs = new Map<string, MockJob>();
const STEP_MS = 1100; // один шаг конвейера в мок-режиме

let mockResultCache: QueryResult | null = null;

async function mockResult(query: string): Promise<QueryResult> {
  if (!mockResultCache) {
    const mod = await import('../mock/result.json');
    mockResultCache = (mod.default ?? mod) as unknown as QueryResult;
  }
  return displayData({ ...mockResultCache, query: query || mockResultCache.query }, 'result');
}

function mockJobState(job: MockJob): {
  done: boolean;
  stage: string;
  log: string[];
  progress: number;
} {
  const elapsed = Date.now() - job.started;
  const passed = Math.min(PIPELINE_STAGES.length, Math.floor(elapsed / STEP_MS));
  const done = passed >= PIPELINE_STAGES.length;
  return {
    done,
    stage: done ? 'готово' : PIPELINE_STAGES[passed],
    log: PIPELINE_STAGES.slice(0, done ? PIPELINE_STAGES.length : passed),
    // Долю мок отдаёт сам, как это делает настоящий стенд: шаги здесь –
    // описания для витрины, а не строки конвейера, и угадывать по ним долю
    // нечему (см. STAGE_MARKS в Progress.tsx).
    progress: done ? 1 : passed / PIPELINE_STAGES.length,
  };
}

// --- публичные вызовы --------------------------------------------------------

/** Настройки запроса, которые выбирает человек на странице поиска. */
export interface QueryOptions {
  /**
   * База знаний методологов – второй канал кандидатов (`use_knowledge_base`).
   * Не задано – как настроен сервис (по умолчанию включена); false – только
   * живой поиск: так проверяют, что сервис находит сам по себе.
   */
  useKnowledgeBase?: boolean;
  /**
   * Глубокий поиск (`deep`): тот же конвейер с бюджетами побольше – до
   * 20 минут. Не задано – как настроен сервис (с 25.09.2026 по умолчанию
   * глубокий, `WS_DEEP_DEFAULT`); интерфейс поле не шлёт. Явное `false` –
   * обычный режим 4–9 минут; он сам берёт готовый глубокий результат, если есть.
   */
  deep?: boolean;
  /**
   * Гипотезы аналитика (`hypotheses`) – третий канал кандидатов: модель называет
   * узкие технологии по теме, каждая проверяется живым поиском. По умолчанию
   * включён; false – кандидаты только из найденных документов.
   */
  hypotheses?: boolean;
}

/** POST /api/query → job_id */
export async function postQuery(text: string, top = 15, options: QueryOptions = {}): Promise<string> {
  if (MOCK) {
    const id = 'mock' + Math.random().toString(36).slice(2, 10);
    mockJobs.set(id, { started: Date.now(), query: text });
    return id;
  }
  const body: Record<string, unknown> = { text, top };
  if (options.useKnowledgeBase !== undefined) body.use_knowledge_base = options.useKnowledgeBase;
  if (options.deep !== undefined) body.deep = options.deep;
  if (options.hypotheses !== undefined) body.hypotheses = options.hypotheses;
  const r = await fetch('/api/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw await asError(r);
  const data = (await r.json()) as { job_id: string };
  return data.job_id;
}

/** GET /api/job/{id} */
export async function getJob(jobId: string, fallbackQuery = ''): Promise<Job> {
  if (MOCK) {
    const job = mockJobs.get(jobId);
    if (!job) {
      // перезагрузили страницу отчёта – отдаём готовый результат сразу
      return displayData<Job>({ status: 'done', stage: 'готово', log: PIPELINE_STAGES, progress: 1,
               result: await mockResult(fallbackQuery) }, 'job');
    }
    const state = mockJobState(job);
    if (!state.done) {
      return displayData<Job>({ status: 'running', stage: state.stage, log: state.log, result: null,
               progress: state.progress }, 'job');
    }
    return displayData<Job>({ status: 'done', stage: 'готово', log: PIPELINE_STAGES, progress: 1,
             result: await mockResult(job.query) }, 'job');
  }
  const r = await fetch(`/api/job/${encodeURIComponent(jobId)}`);
  if (!r.ok) throw await asError(r);
  return displayData((await r.json()) as Job, 'job');
}

/**
 * GET /api/jobs – последние запросы: блок «недавние» на главной и архив
 * отчётов. `offset` пропускает уже показанные строки, считая от новых к
 * старым; им архив листает страницами («показать ещё»).
 */
export async function getRecentJobs(limit = 8, offset = 0): Promise<JobSummary[]> {
  if (MOCK) {
    const mod = await import('../mock/jobs.json');
    const items = ((mod.default ?? mod) as unknown as { items: JobSummary[] }).items ?? [];
    await delay(200);
    return displayData(items.slice(offset, offset + limit), 'jobs');
  }
  const r = await fetch(`/api/jobs?limit=${limit}&offset=${offset}`);
  if (!r.ok) throw await asError(r);
  const data = (await r.json()) as { items: JobSummary[] };
  return displayData(data.items ?? [], 'jobs');
}

/** GET /api/model */
export async function getModel(): Promise<ModelInfo> {
  if (MOCK) {
    const mod = await import('../mock/model.json');
    await delay(350);
    return displayData((mod.default ?? mod) as unknown as ModelInfo, 'model');
  }
  const r = await fetch('/api/model');
  if (!r.ok) throw await asError(r);
  return displayData((await r.json()) as ModelInfo, 'model');
}

/**
 * GET /api/health – берём из него только раздел «страж»: последний вердикт
 * ночной проверки бюджетов источников. Он пишется в лог стенда, но за две
 * недели экспертизы в лог никто не смотрит, поэтому вердикт едет в интерфейс.
 */
export async function getWatchdog(): Promise<Watchdog | null> {
  if (MOCK) return null;
  const r = await fetch('/api/health');
  // 503 – это «стенд деградировал», тело при этом полное и как раз интересное.
  let body: { страж?: Watchdog } | null = null;
  try {
    body = (await r.json()) as { страж?: Watchdog };
  } catch {
    return null;
  }
  return displayData(body?.страж ?? null, 'watchdog');
}

/** GET /api/sources */
export async function getSources(): Promise<SourcesInfo> {
  if (MOCK) {
    const mod = await import('../mock/sources.json');
    await delay(250);
    return displayData((mod.default ?? mod) as unknown as SourcesInfo, 'sources');
  }
  const r = await fetch('/api/sources');
  if (!r.ok) throw await asError(r);
  return displayData((await r.json()) as SourcesInfo, 'sources');
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}
