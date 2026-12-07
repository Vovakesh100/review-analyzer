import http.client
import io
import json
import urllib.error

import pytest

from review_analyzer import llm
from review_analyzer.__main__ import main


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    for provider in llm.PROVIDERS:
        monkeypatch.delenv(provider.key_name, raising=False)
        monkeypatch.delenv(provider.model_name, raising=False)


def answer(text):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}}]}).encode())


def test_uses_the_first_provider_with_a_key(monkeypatch):
    seen = []
    monkeypatch.setenv("GROQ_API_KEY", "k-groq")
    monkeypatch.setattr(llm, "_open", lambda request: seen.append(request) or answer("Итог"))
    assert llm.summarize(["Плохо"]) == ("Groq", "Итог")
    [request] = seen
    assert request.full_url.startswith("https://api.groq.com/")
    assert request.get_header("Authorization") == "Bearer k-groq"
    assert "Плохо" in json.loads(request.data)["messages"][1]["content"]


@pytest.mark.parametrize("broken", [
    urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None),
    urllib.error.URLError("no network"),
    TimeoutError(),
    io.BytesIO(b"not json"),
    io.BytesIO(b'{"choices": []}'),
    io.BytesIO(b'{"choices": [{"message": {"content": null}}]}'),
])
def test_falls_back_to_the_next_provider(monkeypatch, broken):
    monkeypatch.setenv("GEMINI_API_KEY", "k1")
    monkeypatch.setenv("GROQ_API_KEY", "k2")

    def fake(request):
        if "googleapis" not in request.full_url:
            return answer("Итог")
        if isinstance(broken, Exception):
            raise broken
        broken.seek(0)
        return broken

    monkeypatch.setattr(llm, "_open", fake)
    assert llm.summarize(["Плохо"]) == ("Groq", "Итог")


def test_all_failed_message_has_no_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret")

    def fake(request):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(llm, "_open", fake)
    with pytest.raises(llm.LLMError) as error:
        llm.summarize(["Плохо"])
    assert "Gemini" in str(error.value) and "401" in str(error.value)
    assert "super-secret" not in str(error.value)


def test_no_keys():
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY"):
        llm.summarize(["Плохо"])


def test_sends_a_limited_amount_of_text(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    sent = []
    monkeypatch.setattr(llm, "_open", lambda r: sent.append(json.loads(r.data)) or answer("ок"))
    llm.summarize(["ы" * 5000] * 200)
    assert len(sent[0]["messages"][1]["content"]) <= 50 * 503


def test_env_file_does_not_override(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# ключи\nGEMINI_API_KEY="from-file"\nGROQ_API_KEY=from-file\nOPENROUTER_API_KEY=\n')
    monkeypatch.setenv("GROQ_API_KEY", "from-shell")
    llm.load_env(env)
    import os
    assert (os.environ["GEMINI_API_KEY"], os.environ["GROQ_API_KEY"]) == ("from-file", "from-shell")
    assert not os.environ.get("OPENROUTER_API_KEY")
    monkeypatch.delenv("GEMINI_API_KEY")


def test_cli_keeps_working_without_keys(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("review_analyzer.__main__.classify", lambda t: [("negative", 0.9)] * len(t))
    (tmp_path / "r.csv").write_text("text\nПлохая упаковка\n", encoding="utf-8")
    main(["r.csv", "--summary", "--db", "h.db"])
    out = capsys.readouterr().out
    assert "Пересказ не получен" in out and "упаковка: 1" in out


def test_broken_connection_is_not_a_crash(monkeypatch):
    def fake(request):
        raise http.client.IncompleteRead(b"")

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm, "_open", fake)
    with pytest.raises(llm.LLMError, match="Gemini"):
        llm.summarize(["Плохо"])


def test_key_is_trimmed(monkeypatch):
    seen = []
    monkeypatch.setenv("GEMINI_API_KEY", "  secret\n")
    monkeypatch.setattr(llm, "_open", lambda r: seen.append(r) or answer("ок"))
    llm.summarize(["Плохо"])
    assert seen[0].get_header("Authorization") == "Bearer secret"
