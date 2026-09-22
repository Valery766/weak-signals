# Снимки экранов интерфейса

Playwright с локально установленным Google Chrome (`channel: 'chrome'`) —
скачивать Chromium не нужно (из РФ загрузка нестабильна).

    cd tools/screenshots && npm install
    node shots-mock.js http://127.0.0.1:5173 out            # мок-режим (web: npm run mock)
    node shots-real.js http://127.0.0.1:8000 out "запрос"   # реальный API (app.py или контейнер)
    node shots-frames.js out                                # кадры для презентации со стенда: главная,
                                                            # отчёт по разделам, ниже ТОП, исключённые,
                                                            # карточка, модель, источники (1366×768, 2x)

Снимки складываются в папку `out/` (в git не попадают).
