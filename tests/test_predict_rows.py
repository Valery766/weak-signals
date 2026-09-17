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

import openpyxl

ROOT = Path(__file__).resolve().parents[1]


def _load_predict():
    spec = importlib.util.spec_from_file_location("predict_stage1", ROOT / "scripts" / "predict_stage1.py")
    mod = importlib.util.module_from_spec(spec)
    argv = sys.argv
    sys.argv = ["predict_stage1.py"]
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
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
