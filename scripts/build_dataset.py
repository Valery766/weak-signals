#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Сборка датасета «слабых технологических сигналов» из xlsx организаторов.

Вход : signals_100.xlsx (лист «Слабые сигналы», шапка в строках 1-2, данные с 3-й)
Выход: data/dataset/positives.jsonl  (100 строк, label=1)
       data/dataset/README.md        (сводка по областям/стадиям/трендам/доменам)

Поисковые термины (query_en). С 17.09.2026 query_en — не ручной перевод, а
термин, который YandexGPT строит из русского названия по промпту
data/model/translate_prompt.txt (вариант inference_v3; ровно так термин
получает scripts/predict_stage1.py на проверке организаторов). Термины лежат
в data/dataset/terms_inference_v3.json ({id: термин}) — построены
scripts/build_terms_inference.py и приняты его режимом --adopt (он же пишет
словарь data/dataset/query_terms.json и query_en у негативов). При пересборке
query_en берётся из этого файла, ручной термин из таблицы EN ниже сохраняется
в query_en_v1, а query_source = «inference_v3». Если id нет в файле терминов,
сборка падает: вернуть ручные термины молча нельзя, на них модель не обучена.

Запуск: .venv/bin/python scripts/build_dataset.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

try:
    import openpyxl
except ImportError:  # pragma: no cover
    sys.exit("Нужен openpyxl: .venv/bin/pip install openpyxl")

ROOT = Path(__file__).resolve().parents[1]
# Файл организаторов (100 сигналов) лежит вне репозитория: путь задаётся
# переменной WS_XLSX, умолчание ищет его рядом с датасетом.
XLSX = Path(os.environ.get("WS_XLSX") or ROOT / "data" / "dataset" / "signals_100.xlsx")
OUT_DIR = ROOT / "data" / "dataset"
OUT_POS = OUT_DIR / "positives.jsonl"
OUT_README = OUT_DIR / "README.md"
# Принятый набор терминов (см. докстринг): query_en ← термин, query_source ← имя набора.
TERMS_FILE = OUT_DIR / "terms_inference_v3.json"
QUERY_SOURCE = TERMS_FILE.stem.removeprefix("terms_")

# ---------------------------------------------------------------------------
# Английские названия: name_en — точный термин, которым технологию называют
# в TechCrunch/arXiv/отраслевой прессе; второй элемент — прежний ручной поисковый
# запрос (<=4 слов), сейчас он пишется в query_en_v1, а query_en берётся из TERMS_FILE.
# ---------------------------------------------------------------------------
EN: dict[int, tuple[str, str]] = {
    1: ("Quantum-inspired LLM compression for edge hardware", "quantum-inspired model compression"),
    2: ("Identity and access management for AI agents", "AI agent identity management"),
    3: ("Continuous AI red teaming as a service", "continuous AI red teaming"),
    4: ("MCP server security scanners and tool poisoning defense", "MCP server security scanner"),
    5: ("CAD-native engineering intelligence: AI physics surrogates and generative design for manufacturability",
        "AI physics surrogate CAD"),
    6: ("Autonomous procurement and supply chain AI agents", "autonomous procurement AI agents"),
    7: ("Predictive AI agents for data center thermal management", "AI data center cooling"),
    8: ("Neuromorphic (brain-inspired) chips for AI workloads", "neuromorphic AI chips"),
    9: ("Optical circuit switching (OCS) in AI factories", "optical circuit switching datacenter"),
    10: ("KV cache tiering to DRAM, NVMe and parallel file systems", "KV cache tiering offload"),
    11: ("Robot app stores: skill and motion marketplaces", "robot app store skills"),
    12: ("Low-cost quadruped inspection robots beyond the premium segment", "quadruped inspection robots"),
    13: ("Safety certification of physical AI as an adoption bottleneck", "physical AI safety certification"),
    14: ("Teleoperation data as a service for robot training", "robot teleoperation data marketplace"),
    15: ("Injection-attack and deepfake resistant onboarding (NFC anchor plus two-step liveness)",
         "deepfake injection attack IDV"),
    16: ("NPUs inside battery-powered MCUs and SoCs for mass IoT", "MCU NPU battery IoT"),
    17: ("Hybrid event-based vision sensors in production vehicles", "event-based vision automotive"),
    18: ("Orbital edge computing: inference on satellites", "orbital edge computing satellites"),
    19: ("Federated learning as sovereign private deployment infrastructure", "sovereign federated learning"),
    20: ("LLM firewalls and AI runtime gateways at network/edge level", "LLM firewall AI gateway"),
    21: ("Self-healing prompt injection defense for agentic systems", "self-healing prompt injection defense"),
    22: ("AI governance and compliance automation for the EU AI Act (AI-GRC as code)",
         "AI governance automation compliance"),
    23: ("Differentially private synthetic data as an AI training safety control",
         "differentially private synthetic data"),
    24: ("Confidential inference in TEEs with remote attestation and signed receipts",
         "confidential inference TEE attestation"),
    25: ("Statistical text watermarking for LLMs under the EU AI Act", "LLM text watermarking"),
    26: ("Robotics foundation models trained on live factory data", "robotics foundation model factory"),
    27: ("Language-prompted vision foundation models for quality inspection",
         "vision foundation model inspection"),
    28: ("Robot geologist: hyperspectral, XRF, LIBS and 3D sensor fusion with ML for ore discovery",
         "AI mineral exploration"),
    29: ("Agentic AI inside the OT stack (PLC/SCADA/MES/ERP) with audit logs and operator approval gates",
         "agentic AI OT SCADA"),
    30: ("Adaptive autonomous welding with neural vision instead of pre-scanning", "adaptive autonomous robotic welding"),
    31: ("AI operators for virtual power plants: automated multi-market BESS trading",
         "AI virtual power plant"),
    32: ("Next-generation wafer-scale compute with 3D-stacked SRAM/DRAM", "wafer-scale 3D stacked memory"),
    33: ("AI compilers and automated inference optimization as a distinct category",
         "AI compiler inference optimization"),
    34: ("Small modular reactors (SMR) as dedicated power for AI data centers", "SMR AI data center"),
    35: ("Sovereign AI clouds running fully disconnected / air-gapped", "air-gapped sovereign AI cloud"),
    36: ("Dexterous robotic hands as a standalone component market", "dexterous robotic hands market"),
    37: ("Swarm robotics leaving the lab for sorting and field work", "swarm robotics field deployment"),
    38: ("Specialized edge silicon for on-robot VLA model inference", "VLA inference robot chip"),
    39: ("Voice AI agents for debt collection and servicing in emerging markets", "voice AI debt collection"),
    40: ("AI-native core banking systems with agents built in", "AI-native core banking"),
    41: ("On-chain credit scoring and ratings for undercollateralized lending", "onchain credit rating lending"),
    42: ("Non-USD local currency stablecoins and on-chain FX corridors", "local currency stablecoin FX"),
    43: ("Federated learning for cross-bank AML and fraud detection", "federated learning AML banks"),
    44: ("Analog compute-in-memory chips for edge inference", "analog compute-in-memory edge"),
    45: ("Neuromorphic edge processors embedded into standard EDA design flows", "neuromorphic IP EDA flow"),
    46: ("Edge AI orchestration across fleets of thousands of devices", "edge AI fleet orchestration"),
    47: ("Photonic (optical) inference processors for SWaP-constrained systems", "photonic inference SWaP edge"),
    48: ("Machine unlearning for model risk remediation", "machine unlearning remediation"),
    49: ("Interpretability-based safeguards as an operational security control",
         "interpretability-based safeguards"),
    50: ("Cryptographic verification of agent traffic (Web Bot Auth, signed agents)", "Web Bot Auth"),
    51: ("Model signing and AI-SBOM for model supply chain provenance", "AI SBOM model signing"),
    52: ("Chain-of-thought monitoring for deception and scheming detection", "chain-of-thought monitoring scheming"),
    53: ("Industrial time-series foundation models and factory pretraining corpora",
         "industrial time-series foundation models"),
    54: ("On-edge acoustic machine diagnostics fusing sound, vibration and operating mode",
         "acoustic machine diagnostics edge"),
    55: ("AI process control and new in-line AI sensors in semiconductor fabs",
         "AI semiconductor process control"),
    56: ("Edge-to-cloud inference orchestration (telecom grid, on-device offload)",
         "edge cloud inference orchestration"),
    57: ("Capacity-oriented inference: CXL memory pools and LPDDR instead of HBM", "CXL memory pooling inference"),
    58: ("Decentralized / distributed inference networks", "decentralized inference network"),
    59: ("Orbital data centers and inference in space", "orbital data center space"),
    60: ("Photonic / optical processors for AI inference", "photonic computing inference"),
    61: ("Low-cost mass autonomous underwater vehicles as a persistent ocean network",
         "low-cost autonomous underwater vehicles"),
    62: ("Robot insurance underwritten on telemetry and RaaS uptime SLAs", "robot insurance telemetry underwriting"),
    63: ("Touch-conditioned VLA models (tactile manipulation in the loop)", "tactile VLA manipulation"),
    64: ("Egocentric human video as cheap robot training data (human-to-robot transfer)",
         "egocentric video robot learning"),
    65: ("Purpose-Bound Money (PBM): programmable conditional money", "purpose-bound money"),
    66: ("Browser-native autonomous compliance agents for KYC/AML", "browser agents KYC AML"),
    67: ("Machine micropayments over HTTP 402 (pay per API call, streaming payments)",
         "HTTP 402 machine micropayments"),
    68: ("Reusable zero-knowledge verifiable credentials for KYC (zk-KYC)", "zk-KYC reusable credentials"),
    69: ("AI agent payment authorization protocols (x402, AP2, ACP, MPP)", "agentic payments protocol x402"),
    70: ("Liability insurance for the actions of AI agents", "AI agent liability insurance"),
    71: ("Tokenized money market fund shares as mobile collateral", "tokenized MMF collateral"),
    72: ("Multi-step agentic AI workflows executed locally on PC NPUs", "on-device agentic workflow NPU"),
    73: ("On-device fine-tuning and multi-LoRA personalization on smartphones", "on-device LoRA personalization"),
    74: ("Local SLM runtimes as an anti-Big-Tech alternative on laptops and phones", "local SLM runtime"),
    75: ("Device-to-cloud routing layer as a standalone product (hybrid inference routing)",
         "hybrid inference routing"),
    76: ("Certified defense against agent memory and RAG store poisoning", "agent memory poisoning defense"),
    77: ("At-scale backdoor detection in open-weight LLMs", "backdoored LLM detection"),
    78: ("LLM generation of IEC 61131-3 Structured Text PLC code closed on compiler and formal verification",
         "LLM PLC code generation"),
    79: ("Agentic generation of P&ID process diagrams in machine-readable DEXPI", "LLM P&ID DEXPI generation"),
    80: ("Neuromorphic / event-based edge chips for always-on industrial condition monitoring",
         "event-based chip condition monitoring"),
    81: ("Self-learning control loops: reinforcement learning on live industrial controllers",
         "reinforcement learning industrial controller"),
    82: ("Cross-site federated learning between plants and enterprises", "federated learning manufacturing sites"),
    83: ("3D-stacked compute-in-memory (3DIMC) as an HBM alternative", "3D stacked in-memory computing"),
    84: ("Analog in-memory computing", "analog in-memory computing"),
    85: ("In-chip microfluidic cooling with channels etched into silicon", "microfluidic in-chip cooling"),
    86: ("Silicon designed for agentic AI (long context, KV cache, low-latency decode)",
         "agentic AI inference silicon"),
    87: ("Superconducting / cryogenic computing for AI data centers", "superconducting cryogenic computing AI"),
    88: ("Simulation-first robot learning stacks with zero-shot sim-to-real transfer",
         "zero-shot sim-to-real robotics"),
    89: ("Soft robotic cells: physical intelligence embedded in the material itself",
         "soft robotic cells"),
    90: ("Medical microrobots reaching the clinic", "medical microrobots clinical"),
    91: ("Know Your Agent (KYA): verifiable identity and delegated authority for AI agents",
         "Know Your Agent identity"),
    92: ("Benchmarks and stress tests for LLM trading agents in adversarial markets",
         "LLM trading agent benchmark"),
    93: ("Bank deposit tokens on public blockchains", "deposit tokens public blockchain"),
    94: ("Confidential computing on constrained edge devices (TEE and remote attestation on Cortex-M)",
         "TEE attestation microcontroller"),
    95: ("In-sensor / processing-in-pixel computing", "in-sensor processing-in-pixel computing"),
    96: ("Speculative decoding with weight offload to smartphone flash storage",
         "speculative decoding flash offload"),
    97: ("Biohybrid actuators driven by living muscle tissue", "biohybrid muscle actuators"),
    98: ("Self-healing materials and sense-healing electronic skin", "self-healing electronic skin"),
    99: ("Electrohydraulic artificial muscles (HASEL) replacing geared actuators", "HASEL artificial muscles"),
    100: ("Post-quantum cryptography migration in financial infrastructure", "post-quantum cryptography finance"),
}

# ---------------------------------------------------------------------------
# Нормализация стадии и тренда
# ---------------------------------------------------------------------------
# Порядок важен: паттерны проверяются все, берётся максимальная найденная стадия.
# Обоснование «максимума» (а не среднего) — в data/dataset/README.md.
STAGE_PATTERNS: list[tuple[str, str, int]] = [
    ("концепция", r"концепц|исследован", 1),
    ("прототип", r"прототип|poc|proof of concept", 2),
    ("пилот", r"пилот", 3),
    ("внедрение", r"внедрен|мелкосерийн|коммерческ|массов", 4),
]


def norm_stage(raw: str) -> tuple[str, int, float, list[str]]:
    """-> (канон. стадия, stage_points (ведущая), среднее по смешанным, все найденные)."""
    low = (raw or "").lower()
    found = [(name, pts) for name, pat, pts in STAGE_PATTERNS if re.search(pat, low)]
    if not found:
        return "прототип", 2, 2.0, []
    pts = [p for _, p in found]
    lead = max(found, key=lambda x: x[1])
    return lead[0], lead[1], round(sum(pts) / len(pts), 2), [n for n, _ in found]


def norm_trend(raw: str) -> tuple[str, int]:
    # Классифицируем только «шапку» ячейки: после «—» / «:» идёт пояснение,
    # в котором слово «рост» встречается почти всегда и сбивает разметку.
    head = re.split(r"[—–:]", raw or "", maxsplit=1)[0]
    low = head.lower().replace("ё", "е")
    if "быстро" in low:
        return "быстро", 3
    if "растет" in low or "рост" in low:
        return "растёт", 2
    if "стабильн" in low:
        return "стабильно", 1
    return "растёт", 2


# ---------------------------------------------------------------------------
# Парсинг вспомогательных полей
# ---------------------------------------------------------------------------
LINK_RE = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")


def parse_sources(raw: str) -> list[dict]:
    out = []
    for title, url in LINK_RE.findall(raw or ""):
        domain = re.sub(r"^www\.", "", url.split("/")[2].lower())
        year = None
        for cand in re.findall(r"(?<!\d)(20[0-3]\d)", url):
            if 2014 <= int(cand) <= 2027:
                year = int(cand)
                break
        out.append({"title": title.strip(), "url": url, "domain": domain, "year": year})
    return out


def split_companies(raw: str) -> list[str]:
    """Разбиение по запятым вне скобок."""
    if not raw:
        return []
    parts, buf, depth = [], "", 0
    for ch in str(raw):
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append(buf)
            buf = ""
        else:
            buf += ch
    parts.append(buf)
    return [p.strip(" .;") for p in parts if p.strip(" .;")]


def build() -> list[dict]:
    if not XLSX.exists():
        sys.exit(f"нет файла с сигналами: {XLSX}\n"
                 "укажите путь к таблице организаторов: WS_XLSX=/путь/к/файлу.xlsx")
    wb = openpyxl.load_workbook(XLSX, data_only=True)
    ws = wb[wb.sheetnames[0]]
    terms = json.loads(TERMS_FILE.read_text(encoding="utf-8"))
    rows = []
    for r in range(3, ws.max_row + 1):
        num = ws.cell(r, 2).value
        if num is None:
            continue
        sid = int(num)
        name = str(ws.cell(r, 3).value).strip()
        stage_raw = str(ws.cell(r, 7).value or "").strip()
        trend_raw = str(ws.cell(r, 8).value or "").strip()
        stage, s_pts, s_avg, s_all = norm_stage(stage_raw)
        trend, t_pts = norm_trend(trend_raw)
        name_en, query_en_v1 = EN.get(sid, (name, name))
        rid = f"pos-{sid:03d}"
        if not str(terms.get(rid, "")).strip():
            sys.exit(f"ОШИБКА: в {TERMS_FILE.name} нет термина для {rid} — постройте термины "
                     f"scripts/build_terms_inference.py и примите их (--adopt)")
        rows.append(
            {
                "id": rid,
                "name": name,
                "name_en": name_en,
                "query_en": str(terms[rid]).strip(),
                "query_en_v1": query_en_v1,
                "query_source": QUERY_SOURCE,
                "name_ru": name,
                "area": str(ws.cell(r, 4).value or "").strip(),
                "companies": split_companies(ws.cell(r, 5).value),
                "why": str(ws.cell(r, 6).value or "").strip(),
                "stage_raw": stage_raw,
                "stage": stage,
                "stage_points": s_pts,
                "stage_points_avg": s_avg,
                "stage_all": s_all,
                "trend_raw": trend_raw,
                "trend": trend,
                "trend_points": t_pts,
                "score": int(ws.cell(r, 9).value),
                "sources": parse_sources(ws.cell(r, 10).value),
                "label": 1,
            }
        )
    return rows


def summary(rows: list[dict]) -> str:
    def block(title: str, counter: Counter, total: int | None = None) -> str:
        total = total or sum(counter.values())
        lines = [f"### {title}", "", "| значение | шт. | доля |", "|---|---:|---:|"]
        for k, v in counter.most_common():
            lines.append(f"| {k} | {v} | {v / total:.0%} |")
        return "\n".join(lines) + "\n"

    ok = sum(1 for r in rows if r["stage_points"] + r["trend_points"] == r["score"])
    mism = [
        f"{r['id']} ({r['stage']}+{r['trend']}={r['stage_points'] + r['trend_points']} vs {r['score']})"
        for r in rows
        if r["stage_points"] + r["trend_points"] != r["score"]
    ]
    srcs = [s for r in rows for s in r["sources"]]
    dom = Counter(s["domain"] for s in srcs)
    years = Counter(s["year"] for s in srcs if s["year"])

    parts = [
        "# Позитивный класс: сводка по `positives.jsonl`",
        "",
        f"Строк: **{len(rows)}**, все `label=1`. Источник — `signals_100.xlsx` (лист «Слабые сигналы»).",
        f"Сборка: `scripts/build_dataset.py`.",
        "",
        block("Области", Counter(r["area"] for r in rows)),
        block("Стадия (нормализованная)", Counter(r["stage"] for r in rows)),
        block("Тренд упоминаний (нормализованный)", Counter(r["trend"] for r in rows)),
        block("Балл", Counter(r["score"] for r in rows)),
        "### Проверка формулы балла",
        "",
        f"`stage_points + trend_points == score` выполняется в **{ok} из {len(rows)}** строк.",
        "",
        "Стадия нормализуется по **ведущей** (максимальной) из упомянутых в ячейке: формулировки вида",
        "«Прототип/PoC → Раннее внедрение» организаторы оценивали по верхней границе. Среднее по смешанным",
        "стадиям сохранено отдельным полем `stage_points_avg`, список всех найденных — в `stage_all`.",
        "",
        ("Расхождения: " + "; ".join(mism)) if mism else "Расхождений нет.",
        "",
        f"### Источники: {len(srcs)} ссылок, {len(dom)} доменов (в среднем {len(srcs) / len(rows):.1f} на сигнал)",
        "",
        "| домен | ссылок |",
        "|---|---:|",
    ]
    parts += [f"| {d} | {c} |" for d, c in dom.most_common(15)]
    parts += [
        "",
        "### Годы публикации (из URL)",
        "",
        ", ".join(f"{y}: {c}" for y, c in sorted(years.items())),
        "",
    ]
    return "\n".join(parts)


def validate(rows: list[dict]) -> int:
    errs = 0
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        print("ОШИБКА: неуникальные id в positives"), (errs := errs + 1)
    if len(rows) != 100:
        print(f"ОШИБКА: ожидалось 100 позитивов, получено {len(rows)}")
        errs += 1
    for r in rows:
        for f in ("name_en", "query_en", "name_ru", "area", "why", "stage", "trend"):
            if not r[f]:
                print(f"ОШИБКА: пустое поле {f} в {r['id']}")
                errs += 1
        if not r["sources"]:
            print(f"ПРЕДУПРЕЖДЕНИЕ: нет источников в {r['id']}")
    ok = sum(1 for r in rows if r["stage_points"] + r["trend_points"] == r["score"])
    print(f"[check] формула балла: {ok}/{len(rows)} (порог 85)")
    if ok < 85:
        print("ОШИБКА: формула балла воспроизводится хуже порога — почини нормализацию")
        errs += 1

    # негативы и спорные кейсы — если уже созданы
    for fname, need_label in (("negatives.jsonl", 0), ("hard_cases.jsonl", None)):
        p = OUT_DIR / fname
        if not p.exists():
            print(f"[check] {fname}: нет файла")
            continue
        recs = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        nid = [x["id"] for x in recs]
        dup = [k for k, v in Counter(nid).items() if v > 1]
        print(f"[check] {fname}: {len(recs)} строк, уникальных id {len(set(nid))}" + (f", дубли {dup}" if dup else ""))
        if dup:
            errs += 1
        if need_label is not None:
            if any(x.get("label") != need_label for x in recs):
                print(f"ОШИБКА: не все label={need_label} в {fname}")
                errs += 1
            by_type = Counter(x["neg_type"] for x in recs)
            by_area = Counter(x["area"] for x in recs)
            print("         типы:", dict(by_type))
            print("         области:", dict(by_area))
            # пересечение названий с позитивами
            pos_norm = {re.sub(r"[^а-яa-z0-9]", "", r["name_ru"].lower()) for r in rows}
            clash = [x["id"] for x in recs if re.sub(r"[^а-яa-z0-9]", "", x["name_ru"].lower()) in pos_norm]
            if clash:
                print(f"ОШИБКА: негативы дублируют позитивы: {clash}")
                errs += 1
    return errs


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build()
    with OUT_POS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = summary(rows)
    OUT_README.write_text(md, encoding="utf-8")
    print(md)
    print(f"\nЗаписано: {OUT_POS} ({len(rows)} строк), {OUT_README}\n")
    errs = validate(rows)
    print("\nИТОГ:", "OK" if errs == 0 else f"{errs} ошибок")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
