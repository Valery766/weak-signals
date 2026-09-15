// Сквозная проверка: собранный интерфейс + реальный API на 8000.
const { chromium } = require("playwright");

(async () => {
  const base = process.argv[2] || "http://127.0.0.1:8000";
  const out = process.argv[3] || ".";
  const query = process.argv[4] || "перспективные решения в финтехе";
  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const shot = async (name, full = false) => {
    await page.screenshot({ path: `${out}/${name}.png`, fullPage: full });
    console.log("снимок:", name);
  };
  page.on("pageerror", (e) => console.log("ОШИБКА СТРАНИЦЫ:", e.message));
  page.on("console", (m) => { if (m.type() === "error") console.log("console.error:", m.text()); });

  await page.goto(base + "/", { waitUntil: "networkidle" });
  await shot("r01-home");
  await page.locator("textarea, input[type=text]").first().fill(query);
  await page.getByRole("button", { name: /найти/i }).first().click();
  await page.waitForTimeout(5000);
  await shot("r02-progress");
  // Ждём результата до 15 минут: появление счётчиков или текста ошибки.
  const t0 = Date.now();
  let done = false;
  while (Date.now() - t0 < 15 * 60 * 1000) {
    const txt = await page.locator("body").innerText();
    if (/документов обработано/i.test(txt) || /ошибк/i.test(txt)) { done = true; break; }
    await page.waitForTimeout(3000);
  }
  console.log("результат получен:", done, "за", Math.round((Date.now() - t0) / 1000), "с");
  await shot("r03-results");
  await shot("r03-results-full", true);
  const card = page.locator("article, .card, [class*=card]").first();
  if (await card.count()) { await card.click(); await page.waitForTimeout(500); await shot("r04-card-open", true); }
  const rep = page.getByRole("link", { name: /отч/i }).first();
  if (await rep.count()) { await rep.click(); await page.waitForTimeout(2000); await shot("r05-report", true); }
  await page.goto(base + "/model", { waitUntil: "networkidle" });
  await page.waitForTimeout(1000);
  await shot("r06-model", true);
  await browser.close();
})().catch((e) => { console.error("СБОЙ:", e); process.exit(1); });
