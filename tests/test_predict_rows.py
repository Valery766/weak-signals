"""Чтение входного файла организаторов в scripts/predict_stage1.py.

Регрессия 17.09.2026: в xlsx организаторов над строкой заголовков стоит
строка-название «100 слабых технологических сигналов…» из одной ячейки.
Поиск заголовка по подстроке «технолог» принимал её за заголовок, и вместо
названий технологий читались номера строк — на скрытой проверке YandexGPT
переводил бы цифры.
"""

import importlib.util
import sys
from pathlib import Path

import dotenv
import openpyxl

ROOT = Path(__file__).resolve().parents[1]


def _load_predict():
    """Модуль скрипта без чтения .env: ключи API не должны попасть в окружение тестов."""
    spec = importlib.util.spec_from_file_location("predict_stage1", ROOT / "scripts" / "predict_stage1.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod   # dataclass в модуле ищет его в sys.modules
    argv, load = sys.argv, dotenv.load_dotenv
    sys.argv = ["predict_stage1.py"]
    dotenv.load_dotenv = lambda *a, **k: False
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv, dotenv.load_dotenv = argv, load
    return mod


def test_title_row_is_not_taken_for_header(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["100 слабых технологических сигналов · сентябрь 2026"])
    ws.append(["№", "Технология (слабый сигнал)", "Область", "Компании"])
    ws.append([1, "Квантово-инспирированное сжатие моделей", "Edge", "Multiverse"])
    ws.append([2, "Постквантовая криптография в финансовой инфраструктуре", "Финтех", "—"])
    path = tmp_path / "organizers.xlsx"
    wb.save(path)

    rows = _load_predict().read_rows(path, None, None)

    assert [r["name"] for r in rows] == [
        "Квантово-инспирированное сжатие моделей",
        "Постквантовая криптография в финансовой инфраструктуре",
    ]
    assert [r["area"] for r in rows] == ["Edge", "Финтех"]
