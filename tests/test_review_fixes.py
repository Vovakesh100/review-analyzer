import pytest

import src.analysis.morphology as m
from src.core import storage
from src.core.file_handler import FileHandler


def test_zipped_nltk_data_is_not_downloaded_again(monkeypatch):
    def find(path):
        if not path.endswith(".zip"):
            raise LookupError(path)

    calls = []
    monkeypatch.setattr(m.nltk.data, "find", find)
    monkeypatch.setattr(m.nltk, "download", lambda *a, **k: calls.append(a))
    m._ensure_nltk_data()
    assert calls == []


@pytest.mark.parametrize("content", [
    "id;text\n1;кот, спит\n",
    "id,Text\n1,\"кот, спит\"\n",
    "id, text\n1,\"кот, спит\"\n",
])
def test_csv_from_excel(tmp_path, content):
    p = tmp_path / "a.csv"
    p.write_text(content, encoding="utf-8-sig")
    assert FileHandler.read_file(p) == "кот, спит"


def test_only_the_adjacent_preposition_makes_a_noun():
    assert m.analyze("В лесу стали петь").tokens[2].pos == "VERB"
    assert m.analyze("Он пошёл в лес и стал").tokens[4].pos == "CONJ"


def test_search_treats_yo_as_ye(tmp_path):
    db = tmp_path / "t.db"
    r = m.analyze("Пес лает")
    storage.save_document("a", {}, r.tokens, r.bigrams, r.trigrams, r.homonyms, db_path=db)
    assert storage.search_by_lemma("пес", db_path=db)
    assert storage.get_word_contexts("пёс", db_path=db)
