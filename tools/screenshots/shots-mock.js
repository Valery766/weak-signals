// Снимки экранов интерфейса в мок-режиме для визуальной проверки.
const { chromium } = require("playwright");

(async () => {
  const base = process.argv[2] || "http://127.0.0.1:5173";
  const out = process.argv[3] || ".";
  const browser = await chromium.launch({ channel: 'chrome' });
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const shot = async (name, full = true) => {
    await page.screenshot({ path: `${out}/${name}.png`, fullPage: full });
    console.log("снимок:", name);
  };
  page.on("pageerror", (e) => console.log("ОШИБКА СТРАНИЦЫ:", e.message));
  page.on("console", (m) => { if (m.type() === "error") console.log("console.error:", m.text()); });

  await page.goto(base + "/", { waitUntil: "networkidle" });
  await shot("01-home", false);

  const input = page.locator("textarea, input[type=text]").first();
  await input.fill("перспективные решения в финтехе");
  await page.getByRole("button", { name: /найти/i }).first().click();
  await page.waitForTimeout(3000);
  await shot("02-progress", false);
  await page.waitForTimeout(14000);
  await shot("03-results-top", false);
  await shot("03-results-full", true);

  // Развернуть первую карточку.
  const card = page.locator("article, .card, [class*=card]").first();
  if (await card.count()) { await card.click(); await page.waitForTimeout(500); }
  await shot("04-card-open", true);

  const rep = page.getByRole("link", { name: /отч/i }).first();
  if (await rep.count()) { await rep.click(); await page.waitForTimeout(1500); await shot("05-report", true); }

  await page.goto(base + "/model", { waitUntil: "networkidle" });
  await page.waitForTimeout(800);
  await shot("06-model", true);
  await page.goto(base + "/sources", { waitUntil: "networkidle" });
  await page.waitForTimeout(800);
  await shot("07-sources", true);
  await browser.close();
})().catch((e) => { console.error("СБОЙ:", e); process.exit(1); });
