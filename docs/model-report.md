# Отчёт по модели этапа 1

Примеров: 256 (слабых сигналов 100, негативов 156); признаков: 84.
Признаки считаются только по названию технологии через открытые источники (см. `docs/architecture.md`).
Валидация: стратифицированная 5-кратная кросс-валидация, 3 повтора; метрики на out-of-fold предсказаниях.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Логистическая регрессия (порог 0.5) | 0.805 | 0.719 | 0.820 | 0.766 | 0.872 |
| Градиентный бустинг (порог 0.5) | 0.777 | 0.713 | 0.720 | 0.716 | 0.862 |
| Логистическая регрессия (порог 0.38) | 0.805 | 0.695 | 0.890 | 0.781 | 0.872 |

## Устойчивость к смене области (leave-one-area-out, регрессия)

| Область вне обучения | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Edge | 0.881 | 0.789 | 0.938 | 0.857 | 0.928 |
| Защита ИИ | 0.905 | 0.929 | 0.812 | 0.867 | 0.957 |
| Индустриальный ИИ | 0.767 | 0.667 | 0.824 | 0.737 | 0.808 |
| Инфраструктура ИИ | 0.767 | 0.652 | 0.882 | 0.750 | 0.767 |
| Роботы | 0.860 | 0.824 | 0.824 | 0.824 | 0.846 |
| Финтех | 0.744 | 0.636 | 0.824 | 0.718 | 0.871 |

## Самые весомые признаки (коэффициенты регрессии, стандартизованные признаки)

| Признак | Смысл | Коэффициент |
|---|---|---|
| `techcrunch_growth` | рост за 2 года: статьи TechCrunch | +0.623 |
| `techcrunch_active_years` | число активных лет: статьи TechCrunch | +0.580 |
| `yc_slope` | наклон последних 4 лет: стартапы Y Combinator | +0.530 |
| `github_older_share` | доля «старых» упоминаний (старше 4 лет): репозитории GitHub | -0.512 |
| `techcrunch_older_share` | доля «старых» упоминаний (старше 4 лет): статьи TechCrunch | -0.507 |
| `github_active_years` | число активных лет: репозитории GitHub | -0.466 |
| `epo_slope` | наклон последних 4 лет: патентные заявки EPO | +0.455 |
| `arxiv_older_share` | доля «старых» упоминаний (старше 4 лет): препринты arXiv | -0.437 |
| `openalex_older_share` | доля «старых» упоминаний (старше 4 лет): научные публикации (OpenAlex) | -0.391 |
| `arxiv_slope` | наклон последних 4 лет: препринты arXiv | +0.383 |
| `arxiv_growth` | рост за 2 года: препринты arXiv | -0.352 |
| `mean_older_share` | средняя доля упоминаний старше 4 лет по источникам | -0.343 |
| `github_last2` | объём: репозитории GitHub за последние 2 года (лог.) | -0.325 |
| `github_total` | объём: репозитории GitHub за 8 лет (лог.) | -0.316 |
| `github_slope` | наклон последних 4 лет: репозитории GitHub | +0.314 |
| `news_active_years` | число активных лет: новости из RSS-лент | -0.307 |
| `techcrunch_total` | объём: статьи TechCrunch за 8 лет (лог.) | -0.255 |
| `github_recent_share` | доля последних 2 лет: репозитории GitHub | -0.247 |
| `news_30d` | новостей за 30 дней (лог.) | +0.247 |
| `yc_growth` | рост за 2 года: стартапы Y Combinator | -0.241 |
| `breadth` | число источников, где технология найдена | -0.241 |
| `mean_recent_share` | средняя доля последних 2 лет по источникам | -0.241 |
| `code_vs_papers` | перевес кода над публикациями | -0.236 |
| `yc_first_age` | возраст первого упоминания, лет: стартапы Y Combinator | -0.231 |
| `venture` | венчурная активность (стартапы + TechCrunch) | -0.228 |

Положительный коэффициент — признак повышает вероятность «слабого сигнала», отрицательный — понижает.

## Ошибки out-of-fold (порог 0.38): 50

| id | технология | истина | P(сигнал) |
|---|---|---|---|
| pos-011 | Robot app stores: skill and motion marketplaces | 1 | 0.213 |
| pos-012 | Low-cost quadruped inspection robots beyond the premium segment | 1 | 0.232 |
| pos-023 | Differentially private synthetic data as an AI training safety control | 1 | 0.027 |
| pos-025 | Statistical text watermarking for LLMs under the EU AI Act | 1 | 0.257 |
| pos-027 | Language-prompted vision foundation models for quality inspection | 1 | 0.005 |
| pos-031 | AI operators for virtual power plants: automated multi-market BESS trading | 1 | 0.324 |
| pos-039 | Voice AI agents for debt collection and servicing in emerging markets | 1 | 0.314 |
| pos-065 | Purpose-Bound Money (PBM): programmable conditional money | 1 | 0.204 |
| pos-084 | Analog in-memory computing | 1 | 0.029 |
| pos-089 | Soft robotic cells: physical intelligence embedded in the material itself | 1 | 0.145 |
| pos-091 | Know Your Agent (KYA): verifiable identity and delegated authority for AI agents | 1 | 0.263 |
| neg-edge-004 | NVIDIA Jetson edge AI modules | 0 | 0.545 |
| neg-edge-005 | TensorFlow Lite / LiteRT on-device inference | 0 | 0.744 |
| neg-edge-007 | 5G NR | 0 | 0.428 |
| neg-edge-011 | INT8 post-training quantization | 0 | 0.803 |
| neg-edge-014 | Qualcomm Hexagon NPU in smartphones | 0 | 0.459 |
| neg-edge-015 | AI PC / Copilot+ PC | 0 | 0.912 |
| neg-edge-018 | Containers at the edge (K3s, Docker) | 0 | 0.851 |
| neg-ai-sec-020 | Model cards for model reporting | 0 | 0.722 |
| neg-ai-sec-025 | LLM guardrail libraries (NeMo Guardrails, Guardrails AI) | 0 | 0.57 |
| neg-ind-002 | CNN-based visual defect inspection | 0 | 0.887 |
| neg-ind-013 | OEE dashboards and manufacturing BI | 0 | 0.876 |
| neg-ind-021 | Classical time series forecasting (ARIMA, Prophet) | 0 | 0.6 |
| neg-ind-023 | Generative AI for technical documentation | 0 | 0.884 |
| neg-ind-024 | Industrial IoT platforms (MindSphere, Predix) | 0 | 0.905 |
| neg-ind-025 | Edge analytics on industrial gateways | 0 | 0.821 |
| neg-ind-026 | Laboratory information management systems (LIMS) | 0 | 0.53 |
| neg-inf-003 | NVIDIA H100 GPU clusters | 0 | 0.734 |
| neg-inf-005 | InfiniBand interconnect | 0 | 0.838 |
| neg-inf-006 | NVLink GPU interconnect | 0 | 0.514 |
| neg-inf-014 | Direct liquid cooling in data centers | 0 | 0.409 |
| neg-inf-019 | AI factory (vendor marketing term) | 0 | 0.958 |
| neg-inf-022 | ZeRO / model sharding | 0 | 0.585 |
| neg-inf-024 | CXL 2.0 specification | 0 | 0.92 |
| neg-inf-025 | Free cooling / air-side economizers | 0 | 0.903 |
| neg-inf-026 | LLM inference servers (vLLM, TensorRT-LLM) | 0 | 0.803 |
| neg-rob-009 | Aerial survey drones | 0 | 0.759 |
| neg-rob-012 | General-purpose humanoid robots | 0 | 0.904 |
| neg-rob-014 | Robotic automotive assembly | 0 | 0.454 |
| neg-rob-015 | 2D machine vision for pick-and-place | 0 | 0.502 |
| neg-rob-017 | Sidewalk delivery robots | 0 | 0.494 |
| neg-rob-019 | ISO 10218 / ISO/TS 15066 robot safety standards | 0 | 0.935 |
| neg-fin-006 | QR-code instant payments (UPI, SBP, Pix) | 0 | 0.579 |
| neg-fin-013 | Metaverse banking | 0 | 0.668 |
| neg-fin-017 | Card tokenization (Apple Pay, Google Pay) | 0 | 0.563 |
| neg-fin-020 | Retail CBDC pilots | 0 | 0.522 |
| neg-fin-021 | USD stablecoins (USDT, USDC) | 0 | 0.494 |
| neg-fin-022 | Graph analytics for fraud detection | 0 | 0.576 |
| neg-fin-023 | Financial superapps | 0 | 0.432 |
| neg-fin-024 | Document-based eKYC (OCR plus liveness) | 0 | 0.898 |
