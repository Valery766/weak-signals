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
  translation_missing?: boolean;
  extra?: Record<string, unknown>;
}

export interface TrendCardText {
  description?: string;
  advantage?: string;
  case?: string;
  explanation?: string;
  /** Как технологию оценивают аналитические отчёты (ТЗ: «оценки в аналитических отчётах»). */
  reports_assessment?: string;
  /**
   * Оговорки сервиса к тексту карточки. Бэкенд кладёт их сюда, внутрь card;
   * встречается и старая форма — список на самом сигнале (см. Trend).
   */
  card_warnings?: string[] | Record<string, string>;
}

/**
 * Паспорт позиции из базы знаний методологов: строка размеченного датасета,
 * из которой кандидат пришёл во второй канал конвейера. Всё, что здесь есть,
 * написали аналитики заказчика; сервис лишь проверил сигнал живым поиском.
 */
export interface KnowledgePassport {
  id?: string;
  area?: string;
  /** Формулировка методологов. */
  name?: string;
  /** Почему методологи считают это слабым сигналом. */
  why?: string;
  /** Стадия и тренд по разметке (словами). */
  stage?: string;
  trend?: string;
  /** Источники разметки; проверяются в момент запроса и идут в документы позиции. */
  sources?: Array<{ title?: string; url?: string; year?: number }>;
  /** Живой поиск вынес ту же технологию сам — паспорт присоединён к его находке. */
  found_by_search?: boolean;
}

/**
 * Паспорт гипотезы аналитика: узкая технология, которую языковая модель назвала
 * по теме запроса, а живой поиск затем подтвердил документами. Гипотеза — вход
 * поиска, не выдача: без документа позиции нет. Компании здесь — подсказка
 * модели для поиска, не подтверждение.
 */
export interface HypothesisPassport {
  source?: string;
  /** Модель, назвавшая гипотезу (роль «гипотезы аналитика»). */
  model?: string;
  /** Имя гипотезы, как его назвала модель (у совпавшей находки может отличаться от имени позиции). */
  name_en?: string;
  /** Почему модель считает это ранней стадией. */
  why?: string;
  /** Где об этом пишут — подсказка, по каким источникам искать. */
  where?: string;
  aliases?: string[];
  /** Якорь: проект, стандарт, продукт или термин, под которым это ищется (слова модели). */
  anchor?: string;
  /** Самооценка модели 0–1: найдутся ли документы по этому имени. */
  confidence?: number | null;
  companies_hint?: string[];
  generated_at?: string;
  /** Живой поиск вынес ту же технологию сам — паспорт присоединён к его находке. */
  found_by_search?: boolean;
}

/**
 * Откуда позиция: «живой поиск», «база знаний», «живой поиск и база знаний»,
 * «гипотеза аналитика, подтверждена поиском» или «живой поиск и гипотеза аналитика».
 */
export type Origin =
  | 'живой поиск'
  | 'база знаний'
  | 'живой поиск и база знаний'
  | 'гипотеза аналитика, подтверждена поиском'
  | 'живой поиск и гипотеза аналитика'
  | string;

export interface Trend {
  rank: number;
  name_en: string;
  name_ru: string;
  probability: number;
  assessed?: boolean;
  data_quality?: { status: 'complete' | 'partial' | 'unavailable'; observed_features: number; total_features: number; unknown_sources: string[] };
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
  /** Итоговый ранг: вероятность, балл и разнообразие подтверждений. */
  rank_score?: number;
  /** Почему ранг понижен: «подтверждения преимущественно научные» и т. п. */
  rank_penalty?: string;
  /** Доля публикаций и препринтов среди подтверждений (к понижению ранга). */
  paper_share?: number;
  /** Сколько разных типов источников подтверждают сигнал. */
  evidence_kinds?: number;
  /**
   * Поля карточки, которые сервис не смог подтвердить ссылкой на документ.
   * Список имён полей либо «поле → чего не хватает»; интерфейс помечает их.
   * Бэкенд присылает оговорки внутри `card`; здесь — совместимость со старой формой.
   */
  card_warnings?: string[] | Record<string, string>;
  /** Сколько документов и издателей подтверждают само название технологии. */
  name_evidence?: { documents?: number; publishers?: number };
  /** Название-дубль: более широкое понятие, частным случаем которого является сигнал. */
  duplicate_of?: string | null;
  /**
   * Имена, сведённые канонизацией в эту позицию: те же технологии под другими
   * названиями («kya framework» при «know your agent»). Из выдачи они не
   * пропадают — по ним сверяют ТОП со сторонним списком сигналов.
   */
  merged_names?: string[];
  /** Почему эти имена сведены: правило по каждому имени. */
  merged_reason?: string;
  /** Откуда позиция; нет поля — прогон старше 22.09.2026, считаем «живой поиск». */
  origin?: Origin;
  /** Паспорт базы знаний методологов; null или нет поля — позиция только из живого поиска. */
  knowledge_base?: KnowledgePassport | null;
  /** Паспорт гипотезы аналитика; null или нет поля (прогон старше 25.09.2026) — гипотезы не было. */
  hypothesis?: HypothesisPassport | null;
  /**
   * Как получена вероятность: у позиций из базы знаний — «вне обучающей выборки
   * (out-of-fold)», потому что их признаки — обучающий пример модели.
   */
  probability_kind?: string;
  /** Откуда признаки: «поставка: data/features/stage1.jsonl» у позиций из базы знаний. */
  features_source?: string;
}

/**
 * Ссылка на первичный документ у позиции ниже ТОП.
 *
 * Конвейер присылает короткую форму (`title`, `url`, `date`, `source_type`,
 * `trust`) — у этих позиций карточка не пишется, и полного документа с резюме
 * у них нет. Старые прогоны и ручные выгрузки встречаются в форме карточки
 * (`published`, `trust_level`), поэтому интерфейс понимает обе.
 */
export interface AlsoSource {
  title?: string;
  url?: string;
  /** Дата публикации, короткая форма. */
  date?: string;
  /** Дата публикации, форма документа карточки. */
  published?: string;
  source_type?: string;
  source_name?: string;
  language?: string;
  /** Уровень доверия 1–4, короткая форма. */
  trust?: number;
  /** Уровень доверия 1–4, форма документа карточки. */
  trust_level?: number;
}

/**
 * Позиция ниже ТОП: модель признала её слабым сигналом, правила отбора её не
 * сняли, но мест в ТОП-15 не хватило.
 *
 * ТЗ требует карточку с описанием только у ТОП-15, и карточку пишет языковая
 * модель — поэтому здесь её нет, а есть проверяемые поля: вероятность, стадия,
 * тренд, причина понижения ранга и первичные документы.
 */
export interface AlsoIncluded {
  /** Место в общем порядке: 16, 17, … Может отсутствовать — тогда считаем по списку. */
  rank?: number;
  name_en: string;
  name_ru?: string;
  probability?: number;
  score?: number;
  stage?: number;
  stage_ru?: string;
  trend?: number;
  trend_ru?: string;
  /** Почему позиция стоит ниже своей вероятности (см. Trend.rank_penalty). */
  rank_penalty?: string | null;
  rank_score?: number;
  /** До трёх первичных документов. Старая форма — `documents`. */
  sources?: AlsoSource[];
  documents?: AlsoSource[];
  origin?: Origin;
  knowledge_base?: KnowledgePassport | null;
  hypothesis?: HypothesisPassport | null;
  /** Имена, сведённые канонизацией в эту позицию (см. Trend.merged_names). */
  merged_names?: string[];
  merged_reason?: string;
}

export interface ExcludedItem {
  name_en: string;
  name_ru: string;
  probability: number;
  assessed?: boolean;
  score: number;
  exclusion_reason: string;
  /** Сигнал базы знаний методологов, который живой поиск не подтвердил. */
  knowledge_base?: boolean;
  /** Гипотеза аналитика, снятая с причиной (чаще всего — не подтверждена документами). */
  hypothesis?: boolean;
}

/**
 * Счётчики третьего канала — гипотез аналитика (stats.hypotheses). Тождество:
 * generated = checked + cut_by_budget; checked = merged + in_top + below_top +
 * not_confirmed + filtered + rejected + cut_by_deadline. У прогонов старше
 * 25.09.2026 поля нет вовсе.
 */
export interface HypothesesStats {
  enabled?: boolean;
  title?: string;
  model?: string;
  /** Сколько гипотез модель предложила (после снятия рубрик и повторов). */
  generated?: number;
  /** Сколько взято в проверку живым поиском (бюджет канала). */
  checked?: number;
  cut_by_budget?: number;
  /** Совпали с находкой живого поиска или другой позицией — отдельной строки нет. */
  merged?: number;
  /** Подтверждено документами: в ТОП + ниже ТОП. */
  confirmed?: number;
  in_top?: number;
  below_top?: number;
  /** Не подтверждено документами: названы в исключённых. */
  not_confirmed?: number;
  /** Снято фильтром «технология или нет». */
  filtered?: number;
  /** Снято правилами зрелости или моделью — документы были. */
  rejected?: number;
  /** Не проверено: истёк бюджет времени запроса. */
  cut_by_deadline?: number;
  seconds?: number;
  error?: string;
  /** Гипотезы, не дошедшие ни до выдачи, ни до исключённых: признак дефекта, в норме поля нет. */
  lost?: string[];
}

/** Счётчики второго канала кандидатов — базы знаний методологов (stats.knowledge_base). */
export interface KnowledgeStats {
  enabled?: boolean;
  title?: string;
  /** Тема датасета, по которой брались сигналы; null — запрос вне шести тем. */
  area?: string | null;
  /** Сколько сигналов разметки относится к теме запроса. */
  signals?: number;
  /** Сколько из них живой поиск нашёл и сам. */
  found_by_search?: number;
  /** Подтверждено живым поиском: в ТОП + ниже ТОП. */
  confirmed?: number;
  in_top?: number;
  below_top?: number;
  /** Не подтверждено: названы в исключённых с причиной. */
  not_confirmed?: number;
  /** Сигналы, не дошедшие ни до выдачи, ни до исключённых: признак дефекта, в норме поля нет. */
  lost?: string[];
}

/** Классификатор, которым считались кандидаты запроса (stats.classifier). */
export interface ClassifierInfo {
  name?: string;
  file?: string;
  variant?: string;
  terms_style?: string;
  threshold?: number;
  /** true — рабочей модели не было, считала вторая. */
  fallback?: boolean;
  scored?: number;
  labelled_signal?: number;
}

/**
 * Как источник вёл себя за этот прогон (`stats.источники`).
 *
 * Считается окном `ws.sources.health.Window`: именно за запрос, а не с запуска
 * стенда. Источники, которые за прогон не ходили в сеть (всё пришло из кэша),
 * сюда не попадают.
 */
export interface SourceRunHealth {
  название: string;
  обращений: number;
  отказов: number;
  доля_отказов: number;
  доступен: boolean;
  причина?: string | null;
  ответов_из_старого_кэша?: number;
}

export interface Stats {
  documents?: number;
  sources_used?: string[];
  candidates?: number;
  included?: number;
  excluded?: number;
  confident_75?: number;
  seconds?: number;
  classifier?: ClassifierInfo;
  /** Сколько секунд занял каждый шаг конвейера: «сбор документов» → 26.9. */
  timings?: Record<string, number>;
  /** Состояние источников за прогон: ключ реестра («gnews») → счётчики. */
  источники?: Record<string, SourceRunHealth>;
  /**
   * Готовые предупреждения по-русски: «Google News недоступен: …».
   * Пусто или нет поля — все источники отработали штатно.
   */
  предупреждения_источников?: string[];
  /** Позиции ниже ТОП, признанные слабыми сигналами (длина `also_included`). */
  also_included?: number;
  /** База знаний методологов: сколько сигналов темы подтверждено живым поиском. */
  knowledge_base?: KnowledgeStats;
  /** Гипотезы аналитика: сколько предложено, проверено и подтверждено документами. */
  hypotheses?: HypothesesStats;
  /** Режим поиска: «обычный» или «глубокий поиск» (бюджеты ×2, до 20 минут). */
  режим?: string;
  глубокий_поиск?: boolean;
  /** Множитель бюджетов прогона: 2 в глубоком режиме, 1 — если вторую дорожку стенда занимал другой прогон. */
  глубина?: number;
  /** Почему множитель ниже обычного для глубокого режима (адаптивная глубина стенда). */
  глубина_снижена?: string;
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
  /** Узкие фразы: ими спрашивают все источники, в том числе ограниченные по числу запросов. */
  terms_en?: string[];
  /**
   * Широкий список: начинается узкими фразами, дальше идут стартовые фразы
   * направления и пресс-формулировки. Им спрашивают только бесплатные индексы.
   * Поля может не быть — отчёты ранних прогонов его не содержат.
   */
  terms_wide?: string[];
  /** Формулировки деловой прессы — подмножество широкого списка. */
  terms_press?: string[];
  /** Сколько терминов подставлено из заготовок области, а не придумано моделью. */
  seed_terms_used?: number;
}

export interface QueryResult {
  query: string;
  parsed?: ParsedQuery;
  model?: string;
  model_log?: ModelLogEntry[];
  stats?: Stats;
  trends?: Trend[];
  /**
   * Позиции ниже ТОП, которые модель всё равно считает слабыми сигналами.
   * Поля может не быть вовсе: прогоны до 21.09.2026 его не содержат, и
   * интерфейс обязан это пережить, ничего не показывая.
   */
  also_included?: AlsoIncluded[];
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
  /**
   * Доля пройденного, 0…1. Сервер считает её по шагу конвейера, а не по длине
   * лога; поле может отсутствовать (старый стенд) — интерфейс это переживает.
   */
  progress?: number | null;
  /**
   * Предел времени вышел, но прогон продолжается в фоне. Для интерфейса это
   * значит «не переставай опрашивать»: результат обычно доезжает через минуты.
   */
  'продолжается_в_фоне'?: boolean;
}

/**
 * Сводка задания для списка «недавние запросы» и архива отчётов
 * (GET /api/jobs). Всё, кроме номера задания, может не прийти: архив листает
 * и старые прогоны, и незавершённые задания.
 */
export interface JobSummary {
  job_id: string;
  query?: string;
  status?: JobStatus;
  trends?: number;
  seconds?: number | null;
  created_at?: string | null;
  finished_at?: string | null;
  error?: string | null;
  /** Область из разбора запроса; null у заданий, поднятых из базы без результата. */
  area?: string | null;
}

export interface Coefficient {
  feature: string;
  ru?: string;
  coef: number;
}

/**
 * Паспорт одной модели из `GET /api/model` → `models.<ключ>`.
 * Значения приходят с бэкенда как есть (часть ключей — русские), страница
 * «Модель» их только показывает и ничего не досочиняет.
 */
export interface ModelCard {
  key?: string;
  /** Человекочитаемое имя модели. */
  name?: string;
  /** Роль: «рабочая: оба этапа» / «альтернатива: по умолчанию не используется». */
  role?: string;
  file?: string;
  features?: string;
  /** Какой вариант обучения должен лежать в файле. */
  variant?: string;
  /** Какой вариант лежит в файле на самом деле (по отпечатку коэффициентов). */
  actual_variant?: string | null;
  terms_style?: string;
  used_for?: string;
  report?: string;
  /** Команда, которой модель воспроизводится. */
  train_cmd?: string;
  live_terms?: string;
  /** Проверки, которые нельзя пересчитать без сети. */
  checks?: Record<string, string | number | null>;
  threshold?: number | null;
  n_features?: number | null;
  /** Метрики из data/model/<модель>-metrics.json; ключи русские. */
  metrics?: Record<string, unknown>;
  coefficients?: Coefficient[];
  'файл_есть'?: boolean;
  'загружена'?: boolean;
}

export interface ModelInfo {
  /** Порог рабочей модели. */
  threshold: number;
  /** Сильнейшие коэффициенты рабочей модели. */
  coefficients: Coefficient[];
  report_md?: string;
  /** Ключ модели, которой классифицируются кандидаты этапа 2. */
  query_model?: string | null;
  /** Правило маршрутизации /api/classify. */
  classify_rule?: string;
  /** Чем проверка названия отличается от этапа 2 и как повторить число из ТОП. */
  stage2_rule?: string;
  /** Предупреждения о состоянии файлов моделей. */
  warnings?: string[];
  /** Паспорта всех моделей сервиса. */
  models?: Record<string, ModelCard>;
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

/**
 * Раздел «страж» из GET /api/health: последний вердикт ночной проверки
 * бюджетов источников (`tools/stand_budget.py`, таймер ws-budget).
 */
export interface Watchdog {
  итог?: string;
  проверено?: string | null;
  сколько_часов_назад?: number;
  устарел?: boolean;
  тревоги?: string[];
  вердикты?: { источник?: string; уровень?: string; текст?: string }[];
}
