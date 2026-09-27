from types import SimpleNamespace

import pytest

from ws.relevance import document_direction_conflict


@pytest.mark.parametrize("title", [
    "Quantum-resistant cryptography for IoT devices",
    "On-device machine learning on Arduino microcontrollers",
    "Deep learning for medical imaging",
    "Нейронная сеть на микроконтроллере",
])
def test_explicit_other_application_is_not_fintech(title):
    assert document_direction_conflict("fintech перспективные решения в финтехе",
                                       [{"title": title}])


@pytest.mark.parametrize("snippet", [
    "The bank tests cryptography for payment authorization.",
    "On-device fraud detection for financial transactions.",
    "Microcontroller cryptography for ATM authentication.",
    "Испытание защиты платёжных данных банковских клиентов.",
])
def test_financial_application_in_the_document_prevents_rejection(snippet):
    assert not document_direction_conflict("fintech", [{"title": "IoT cryptography",
                                                        "snippet": snippet}])


def test_independent_financial_confirmation_is_enough():
    docs = [{"title": "Cryptography for IoT"}, {"title": "Bank payment pilot"}]
    assert not document_direction_conflict("fintech", docs)


@pytest.mark.parametrize("topic", ["edge computing", "robotics", "agriculture"])
def test_other_queries_are_unchanged(topic):
    assert not document_direction_conflict(topic, [{"title": "Arduino IoT"}])


@pytest.mark.parametrize("docs", [[], [{}], [{"title": "Quantum cryptography"}]])
def test_missing_or_generic_evidence_is_not_counter_evidence(docs):
    assert not document_direction_conflict("fintech", docs)


def test_object_documents_and_publisher_name_not_used_as_financial_proof():
    doc = SimpleNamespace(title="Machine learning on Arduino", snippet=None,
                          source_name="Financial News")
    assert document_direction_conflict("финансовые технологии", [doc])


def test_financing_a_startup_is_not_a_financial_application():
    assert document_direction_conflict("fintech", [
        {"title": "IoT startup raises a funding round", "snippet": "Investors funded development."}])
