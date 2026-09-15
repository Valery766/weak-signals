# Отчёт по модели этапа 1

Примеров: 256 (слабых сигналов 100, негативов 156); признаков: 84.
Признаки считаются только по названию технологии через открытые источники (см. `docs/architecture.md`).
Валидация: стратифицированная 5-кратная кросс-валидация, 3 повтора; метрики на out-of-fold предсказаниях.

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Логистическая регрессия (порог 0.5) | 0.816 | 0.743 | 0.810 | 0.775 | 0.878 |
| Градиентный бустинг (порог 0.5) | 0.773 | 0.714 | 0.700 | 0.707 | 0.861 |
| Логистическая регрессия (порог 0.44) | 0.816 | 0.719 | 0.870 | 0.787 | 0.878 |

## Устойчивость к смене области (leave-one-area-out, регрессия)

| Область вне обучения | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Edge | 0.810 | 0.682 | 0.938 | 0.789 | 0.930 |
| Защита ИИ | 0.905 | 0.929 | 0.812 | 0.867 | 0.952 |
| Индустриальный ИИ | 0.767 | 0.667 | 0.824 | 0.737 | 0.817 |
| Инфраструктура ИИ | 0.721 | 0.600 | 0.882 | 0.714 | 0.765 |
| Роботы | 0.860 | 0.824 | 0.824 | 0.824 | 0.857 |
| Финтех | 0.744 | 0.636 | 0.824 | 0.718 | 0.887 |

## Самые весомые признаки (коэффициенты регрессии, стандартизованные признаки)

| Признак | Смысл | Коэффициент |
|---|---|---|
| `techcrunch_active_years` | число активных лет: статьи TechCrunch | +0.730 |
| `github_older_share` | доля «старых» упоминаний (старше 4 лет): репозитории GitHub | -0.542 |
| `yc_slope` | наклон последних 4 лет: стартапы Y Combinator | +0.526 |
| `techcrunch_older_share` | доля «старых» упоминаний (старше 4 лет): статьи TechCrunch | -0.524 |
| `techcrunch_growth` | рост за 2 года: статьи TechCrunch | +0.488 |
| `github_active_years` | число активных лет: репозитории GitHub | -0.481 |
| `epo_slope` | наклон последних 4 лет: патентные заявки EPO | +0.448 |
| `arxiv_older_share` | доля «старых» упоминаний (старше 4 лет): препринты arXiv | -0.443 |
| `openalex_older_share` | доля «старых» упоминаний (старше 4 лет): научные публикации (OpenAlex) | -0.421 |
| `arxiv_slope` | наклон последних 4 лет: препринты arXiv | +0.370 |
| `arxiv_growth` | рост за 2 года: препринты arXiv | -0.356 |
| `mean_older_share` | средняя доля упоминаний старше 4 лет по источникам | -0.344 |
| `github_slope` | наклон последних 4 лет: репозитории GitHub | +0.344 |
| `mean_recent_share` | средняя доля последних 2 лет по источникам | -0.333 |
| `github_last2` | объём: репозитории GitHub за последние 2 года (лог.) | -0.326 |
| `github_total` | объём: репозитории GitHub за 8 лет (лог.) | -0.323 |
| `techcrunch_total` | объём: статьи TechCrunch за 8 лет (лог.) | -0.303 |
| `techcrunch_slope` | наклон последних 4 лет: статьи TechCrunch | +0.296 |
| `news_active_years` | число активных лет: новости из RSS-лент | -0.291 |
| `venture` | венчурная активность (стартапы + TechCrunch) | -0.275 |
| `n_old` | число источников, где технология известна 6+ лет | +0.249 |
| `github_recent_share` | доля последних 2 лет: репозитории GitHub | -0.248 |
| `breadth` | число источников, где технология найдена | -0.236 |
| `code_vs_papers` | перевес кода над публикациями | -0.228 |
| `yc_last2` | объём: стартапы Y Combinator за последние 2 года (лог.) | -0.213 |

Положительный коэффициент — признак повышает вероятность «слабого сигнала», отрицательный — понижает.

## Ошибки out-of-fold (порог 0.44): 47

| id | технология | истина | P(сигнал) |
|---|---|---|---|
| pos-011 | Robot app stores: skill and motion marketplaces | 1 | 0.244 |
| pos-012 | Low-cost quadruped inspection robots beyond the premium segment | 1 | 0.216 |
| pos-017 | Hybrid event-based vision sensors in production vehicles | 1 | 0.36 |
| pos-023 | Differentially private synthetic data as an AI training safety control | 1 | 0.028 |
| pos-025 | Statistical text watermarking for LLMs under the EU AI Act | 1 | 0.294 |
| pos-027 | Language-prompted vision foundation models for quality inspection | 1 | 0.008 |
| pos-031 | AI operators for virtual power plants: automated multi-market BESS trading | 1 | 0.345 |
| pos-039 | Voice AI agents for debt collection and servicing in emerging markets | 1 | 0.331 |
| pos-058 | Decentralized / distributed inference networks | 1 | 0.363 |
| pos-065 | Purpose-Bound Money (PBM): programmable conditional money | 1 | 0.231 |
| pos-084 | Analog in-memory computing | 1 | 0.03 |
| pos-089 | Soft robotic cells: physical intelligence embedded in the material itself | 1 | 0.166 |
| pos-091 | Know Your Agent (KYA): verifiable identity and delegated authority for AI agents | 1 | 0.266 |
| neg-edge-004 | NVIDIA Jetson edge AI modules | 0 | 0.579 |
| neg-edge-005 | TensorFlow Lite / LiteRT on-device inference | 0 | 0.759 |
| neg-edge-007 | 5G NR | 0 | 0.456 |
| neg-edge-011 | INT8 post-training quantization | 0 | 0.818 |
| neg-edge-014 | Qualcomm Hexagon NPU in smartphones | 0 | 0.485 |
| neg-edge-015 | AI PC / Copilot+ PC | 0 | 0.939 |
| neg-edge-018 | Containers at the edge (K3s, Docker) | 0 | 0.852 |
| neg-ai-sec-020 | Model cards for model reporting | 0 | 0.715 |
| neg-ai-sec-025 | LLM guardrail libraries (NeMo Guardrails, Guardrails AI) | 0 | 0.517 |
| neg-ind-002 | CNN-based visual defect inspection | 0 | 0.879 |
| neg-ind-013 | OEE dashboards and manufacturing BI | 0 | 0.868 |
| neg-ind-021 | Classical time series forecasting (ARIMA, Prophet) | 0 | 0.615 |
| neg-ind-023 | Generative AI for technical documentation | 0 | 0.897 |
| neg-ind-024 | Industrial IoT platforms (MindSphere, Predix) | 0 | 0.895 |
| neg-ind-025 | Edge analytics on industrial gateways | 0 | 0.772 |
| neg-ind-026 | Laboratory information management systems (LIMS) | 0 | 0.447 |
| neg-inf-003 | NVIDIA H100 GPU clusters | 0 | 0.651 |
| neg-inf-005 | InfiniBand interconnect | 0 | 0.781 |
| neg-inf-006 | NVLink GPU interconnect | 0 | 0.485 |
| neg-inf-019 | AI factory (vendor marketing term) | 0 | 0.956 |
| neg-inf-022 | ZeRO / model sharding | 0 | 0.621 |
| neg-inf-024 | CXL 2.0 specification | 0 | 0.923 |
| neg-inf-025 | Free cooling / air-side economizers | 0 | 0.904 |
| neg-inf-026 | LLM inference servers (vLLM, TensorRT-LLM) | 0 | 0.826 |
| neg-rob-009 | Aerial survey drones | 0 | 0.766 |
| neg-rob-012 | General-purpose humanoid robots | 0 | 0.885 |
| neg-rob-014 | Robotic automotive assembly | 0 | 0.473 |
| neg-rob-017 | Sidewalk delivery robots | 0 | 0.516 |
| neg-rob-019 | ISO 10218 / ISO/TS 15066 robot safety standards | 0 | 0.929 |
| neg-fin-006 | QR-code instant payments (UPI, SBP, Pix) | 0 | 0.505 |
| neg-fin-013 | Metaverse banking | 0 | 0.584 |
| neg-fin-017 | Card tokenization (Apple Pay, Google Pay) | 0 | 0.59 |
| neg-fin-021 | USD stablecoins (USDT, USDC) | 0 | 0.475 |
| neg-fin-024 | Document-based eKYC (OCR plus liveness) | 0 | 0.902 |
