import sqlite3

from src.analysis.morphology import analyze
from src.core import storage


def _save(db, name, text):
    r = analyze(text)
    storage.save_document(name, {}, r.tokens, db_path=db)


def test_frequency_is_a_count(tmp_path):
    db = tmp_path / "t.db"
    _save(db, "a", "кот кот кот пес")
    top = storage.get_top_words(db_path=db)[0]
    assert (top["lemma"], top["freq"], top["pct"]) == ("кот", 3, 75.0)


def test_percent_over_all_documents(tmp_path):
    db = tmp_path / "t.db"
    _save(db, "a", "кот")
    _save(db, "b", "пес пес пес")
    assert {w["lemma"]: w["pct"] for w in storage.get_top_words(db_path=db)} == {"пёс": 75.0, "кот": 25.0}


def test_resave_replaces(tmp_path):
    db = tmp_path / "t.db"
    _save(db, "a", "кот")
    _save(db, "a", "кот")
    assert storage.get_top_words(db_path=db)[0]["freq"] == 1


def test_only_queried_data_is_stored(tmp_path):
    db = tmp_path / "t.db"
    storage.save_document("a", {}, analyze("кот спит").tokens, db_path=db)
    conn = sqlite3.connect(db)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    conn.close()
    assert tables - {"sqlite_sequence"} == {"documents", "words"}
