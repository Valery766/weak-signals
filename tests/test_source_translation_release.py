"""Действительный перевод и недостающий перевод различимы без сети."""
from ws.stage2 import attach_source_summaries


def test_short_response_marks_missing_tail_without_shift():
    docs = [{"language": "en"}, {"language": "en"}, {"language": "ru"}]
    assert attach_source_summaries(docs, ["Русское резюме"]) == 1
    assert docs[0]["summary_ru"] == "Русское резюме"
    assert docs[0]["auto_translated"] is True
    assert docs[1]["summary_ru"] == ""
    assert docs[1]["translation_missing"] is True
    assert docs[1]["auto_translated"] is False
    assert docs[2]["translation_missing"] is False


def test_invalid_or_whitespace_values_are_not_translations():
    docs = [{"language": "en"}, {"language": "it"}, {"language": "ru-RU"}]
    assert attach_source_summaries(docs, ["  ", {"text": "x"}, "Резюме"]) == 2
    assert all(not d["auto_translated"] for d in docs)
    assert docs[2]["summary_ru"] == "Резюме"


def test_existing_summary_is_preserved_when_new_answer_is_missing():
    docs = [{"language": "en", "summary_ru": " Уже получено ", "auto_translated": False}]
    assert attach_source_summaries(docs, None) == 0
    assert docs[0]["summary_ru"] == "Уже получено"
    assert docs[0]["auto_translated"] is True


def test_unknown_language_is_not_automatically_foreign():
    docs = [{"language": None}]
    assert attach_source_summaries(docs, ["Резюме"]) == 0
    assert docs[0]["auto_translated"] is False
