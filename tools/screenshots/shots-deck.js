// Кадры под рамки шаблона презентации: узкое окно (текст крупнее) и точная
// обрезка от заголовка раздела на нужную пропорцию рамки.
//
//   node tools/screenshots/shots-deck.js <каталог> [job] [ширина] [высота]
//
// Пропорции рамок берутся из макетов «1_Демо_1» и «Фотографии»
// (4,51 × 2,50″, 7,44 × 3,26″, 4,82 × 5,67″).
const { chromium } = require("playwright");

const SHOTS = [
  { name: "shot-excluded", re: /Исключённые кандидаты/, ratio: 4.51 / 2.50 },
  { name: "shot-below-top", re: /Также признаны слабыми сигналами/, ratio: 4.51 / 2.50 },
  { name: "shot-top15", re: /ТОП-15 слабых сигналов/, ratio: 7.44 / 3.26 },
  { name: "shot-card", re: /Знай своего агента/, ratio: 4.82 / 5.67, last: true },
];

(async () => {
  const base = "https://signals.digital-projects.tech";
  const out = process.argv[2];
  const job = process.argv[3] || "5f1b550f3436";
  const width = Number(process.argv[4] || 1100);
  const height = Number(process.argv[5] || 700);

  const browser = await chromium.launch({ channel: "chrome" });
  const page = await browser.newPage({
    viewport: { width, height }, deviceScaleFactor: 2,
  });
  await page.goto(`${base}/report/${job}`, { waitUntil: "networkidle" });
  await page.waitForTimeout(1500);
  // разворачиваем всё, что скрыто под «показать ещё»
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await page.waitForTimeout(800);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(400);

  const pageHeight = await page.evaluate(() => document.body.scrollHeight);
  for (const { name, re, ratio, last } of SHOTS) {
    const el = last ? page.getByText(re).last() : page.getByText(re).first();
    const count = await el.count();
    if (!count) { console.log("нет заголовка:", name); continue; }
    // заголовок карточки бывает узким (номер в отдельном теге), поэтому
    // ширину колонки берём у ближайшего достаточно широкого предка
    const box = await el.evaluate((node, vw) => {
      const r = node.getBoundingClientRect();
      let wide = node;
      while (wide.parentElement && wide.getBoundingClientRect().width < vw * 0.7) {
        wide = wide.parentElement;
      }
      const w = wide.getBoundingClientRect();
      return { x: w.x + window.scrollX, y: r.y + window.scrollY, w: w.width };
    }, width);
    // ширина колонки содержимого: заголовок — блочный элемент
    const pad = 14;
    const x = Math.max(0, box.x - pad);
    const w = Math.min(box.w + pad * 2, width - x);
    const h = Math.min(Math.round(w / ratio), pageHeight - box.y + pad);
    const clip = { x, y: Math.max(0, box.y - pad), width: w, height: h };
    await page.screenshot({ path: `${out}/${name}.png`, fullPage: true, clip });
    console.log("кадр:", name, JSON.stringify(clip));
  }
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
