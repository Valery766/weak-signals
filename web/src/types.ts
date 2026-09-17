// Типы ответов REST API. Соответствуют docs/api.md.
// Поля, которые бэкенд может не прислать, помечены как необязательные.

export interface Predictor {
  feature: string;
  ru?: string;
  value: number;
  contribution: number;
}

export interface SourceDocument {
  title: string;
  url?: string;
  published?: string;
  source_name?: string;
  source_type?: string;
  language?: string;
  trust_level?: number;
  snippet?: string;
  summary_ru?: string;
  auto_translated?: boolean;
  extra?: Record<string, unknown>;
}

export interface TrendCardText {
  description?: string;
  advantage?: string;
  case?: string;
  explanation?: string;
  /** Как технологию оценивают аналитические отчёты (ТЗ: «оценки в аналитических отчётах»). */
  reports_assessment?: string;
}

export interface Trend {
  rank: number;
  name_en: string;
  name_ru: string;
  probability: number;
  score: number;
  stage?: number;
  stage_ru?: string;
  trend?: number;
  trend_ru?: string;
  predictors?: Predictor[];
  card?: TrendCardText;
  documents?: SourceDocument[];
  features?: Record<string, number>;
  /** Сколько подтверждений пришло из аналитических отчётов. */
  report_sources?: number;
}

export interface ExcludedItem {
  name_en: string;
  name_ru: string;
  probability: number;
  score: number;
  exclusion_reason: string;
}

export interface Stats {
  documents?: number;
  sources_used?: string[];
  candidates?: number;
  included?: number;
  excluded?: number;
  confident_75?: number;
  seconds?: number;
}

export interface ModelLogEntry {
  step: string;
  model?: string;
  tokens_in?: number;
  tokens_out?: number;
  latency_ms?: number;
}

export interface ParsedQuery {
  area?: string;
  topic_ru?: string;
  topic_en?: string;
  terms_en?: string[];
}

export interface QueryResult {
  query: string;
  parsed?: ParsedQuery;
  model?: string;
  model_log?: ModelLogEntry[];
  stats?: Stats;
  trends?: Trend[];
  excluded?: ExcludedItem[];
  feature_names_ru?: Record<string, string>;
}

export type JobStatus = 'queued' | 'running' | 'done' | 'error';

export interface Job {
  status: JobStatus;
  stage?: string;
  log?: string[];
  result?: QueryResult | null;
  error?: string;
  area?: string;
  /** Позиция в очереди, если задание ещё не взято воркером (1 — следующее). */
  queue_position?: number | null;
  queue_size?: number;
  seconds?: number | null;
  created_at?: string | null;
  finished_at?: string | null;
}

/** Сводка задания для списка «недавние запросы» (GET /api/jobs). */
export interface JobSummary {
  job_id: string;
  query: string;
  status: JobStatus;
  trends: number;
  seconds?: number | null;
  created_at?: string | null;
  finished_at?: string | null;
  error?: string | null;
}

export interface Coefficient {
  feature: string;
  ru?: string;
  coef: number;
}

export interface ModelInfo {
  threshold: number;
  coefficients: Coefficient[];
  report_md?: string;
}

export interface SourceInfo {
  key: string;
  name: string;
  type: string;
  trust_level: number;
}

export interface SourcesInfo {
  sources: SourceInfo[];
}
