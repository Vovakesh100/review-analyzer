import pytest
from fastapi.testclient import TestClient

from review_analyzer import llm, web


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(web, "classify",
                        lambda ts: [("negative" if "плох" in t.lower() else "positive", 0.9) for t in ts])
    monkeypatch.delenv("ENABLE_WEB_SUMMARY", raising=False)
    return TestClient(web.app)


def upload(client, content, name="r.csv", **data):
    return client.post("/analyze", files={"file": (name, content, "text/csv")}, data=data)


def test_form(client):
    page = client.get("/")
    assert page.status_code == 200 and 'type="file"' in page.text
    assert 'name="summary"' not in page.text


def test_report(client):
    page = upload(client, "text\nПлохая упаковка\nХорошо\n".encode())
    assert page.status_code == 200
    assert "упаковка" in page.text and "Всего: 2" in page.text


@pytest.mark.parametrize("content, status, message", [
    (b"text\n", 400, "нет отзывов"),
    (b"\x89PNG\x00", 400, "не текстовый файл"),
    (b"text\n" + b"a\n" * 501, 400, "не больше 500"),
    (b"text\n" + b"a" * 1_100_000, 413, "слишком большой"),
])
def test_bad_uploads(client, content, status, message):
    page = upload(client, content)
    assert page.status_code == status and message in page.text


def test_file_name_is_escaped(client):
    page = upload(client, "text\nХорошо\n".encode(), name="<img src=x>.csv")
    assert "<img" not in page.text


def test_summary_is_off_unless_enabled(client, monkeypatch):
    monkeypatch.setattr(llm, "summarize", lambda reviews: pytest.fail("не должно вызываться"))
    assert upload(client, "text\nПлохо\n".encode(), summary="on").status_code == 200


def test_summary_when_enabled(client, monkeypatch):
    monkeypatch.setenv("ENABLE_WEB_SUMMARY", "1")
    monkeypatch.setattr(llm, "summarize", lambda reviews: ("Gemini", "Главная <проблема>"))
    assert 'name="summary"' in client.get("/").text
    assert "Главная &lt;проблема&gt;" in upload(client, "text\nПлохо\n".encode(), summary="on").text


def test_summary_failure_keeps_the_report(client, monkeypatch):
    def fail(reviews):
        raise llm.LLMError("Gemini: 429")

    monkeypatch.setenv("ENABLE_WEB_SUMMARY", "1")
    monkeypatch.setattr(llm, "summarize", fail)
    page = upload(client, "text\nПлохо\n".encode(), summary="on")
    assert page.status_code == 200 and "Пересказ не получен" in page.text and "Всего: 1" in page.text
