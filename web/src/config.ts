// Реквизиты сервиса. Здесь же адрес стенда – он попадает в колонтитул
// печатного отчёта, поэтому лежит в одном месте, а не в разметке страницы.

export const SERVICE_HOST = 'signals.digital-projects.tech';
export const SERVICE_URL = `https://${SERVICE_HOST}`;
export const SERVICE_NAME = 'Слабые сигналы';
export const TEAM = 'unecon.tech';

/** Открытый репозиторий решения – ссылка из футера. */
export const REPO_URL = 'https://sourcecraft.dev/lct-hackaton-2026/case-11-trend-analysis-finance-team-21';

/** Подпись под отчётом и в колонтитуле: кто и чем сформировал документ. */
export const REPORT_SIGNATURE = `${SERVICE_NAME} · ${TEAM} · ${SERVICE_HOST}`;
