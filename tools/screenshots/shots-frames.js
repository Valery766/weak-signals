// Кадры для презентации: окна 1366×768 по заголовкам разделов отчёта и главной.
const { chromium } = require("playwright");
(async () => {
  const base = "https://signals.digital-projects.tech";
  const out = process.argv[2];
  const job = process.argv[3];
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, deviceScaleFactor: 2 });
  const shot = async (name) => { await page.screenshot({ path: `${out}/${name}.png` }); console.log("кадр:", name); };
  const scrollToText = async (re, dy = -16) => {
    const h = page.getByText(re).first();
    await h.scrollIntoViewIfNeeded();
    await page.evaluate((d) => window.scrollBy(0, d), dy);
    await page.waitForTimeout(400);
  };
  await page.goto(base + "/", { waitUntil: "networkidle" });
  await shot("01-главная");
  // результат на странице поиска — открыть через «недавние запросы»
  await page.getByRole("link", { name: /защита систем искусственного интеллекта/i }).first().click();
  await page.waitForTimeout(2500);
  await shot("02-отчёт-шапка");
  await scrollToText(/Сводка запроса/);
  await shot("03-сводка-и-база-знаний");
  await scrollToText(/ТОП-15 слабых сигналов/);
  await shot("04-топ-15");
  await page.evaluate(() => window.scrollBy(0, 700)); await page.waitForTimeout(300);
  await shot("05-топ-15-продолжение");
  await scrollToText(/Также признаны слабыми сигналами/);
  await shot("06-ниже-топ");
  await scrollToText(/Исключённые кандидаты|Исключено с причиной|Исключённые/);
  await shot("07-исключённые");
  // первая карточка целиком: заголовок раздела сигнала № 1 (после таблицы ТОП)
  const h1 = page.locator("h2, h3").filter({ hasText: /red-teaming|red teaming/i }).first();
  await h1.scrollIntoViewIfNeeded();
  await page.evaluate(() => window.scrollBy(0, -16));
  await page.waitForTimeout(400);
  await shot("08-карточка-1");
  await page.evaluate(() => window.scrollBy(0, 700)); await page.waitForTimeout(300);
  await shot("09-карточка-1-источники");
  await page.goto(base + "/model", { waitUntil: "networkidle" }); await page.waitForTimeout(800);
  await shot("10-модель");
  await page.evaluate(() => window.scrollBy(0, 700)); await page.waitForTimeout(300);
  await shot("11-модель-признаки");
  await page.goto(base + "/sources", { waitUntil: "networkidle" }); await page.waitForTimeout(800);
  await shot("12-источники");
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
