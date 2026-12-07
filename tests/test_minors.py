import pytest

from src.analysis.char_stats import CharStats
from src.analysis.frequency import FrequencyAnalyzer
from src.analysis.morphology import analyze
from src.core import file_handler, storage
from src.main import main


def _db(tmp_path):
    db = tmp_path / "t.db"
    r = analyze("Коты спят")
    storage.save_document("a", {}, r.tokens, r.bigrams, r.trigrams, r.homonyms, db_path=db)
    return db


def test_summary_uses_requested_top():
    stats = CharStats(n_gram_size=1)
    stats.process_text("аааб")
    summary = FrequencyAnalyzer(stats).get_summary(1)
    assert (summary["top_10_total_percent"], summary["others_count"]) == (75.0, 1)


@pytest.mark.parametrize("flag", ["--search-lemma", "--show-contexts"])
def test_empty_query_is_rejected(tmp_path, flag):
    with pytest.raises(SystemExit):
        main([flag, "", "--db", str(_db(tmp_path))])


@pytest.mark.parametrize("pattern", ["%", "_"])
def test_search_has_no_wildcards(tmp_path, pattern):
    assert storage.search_by_lemma(pattern, db_path=_db(tmp_path)) == []


@pytest.mark.parametrize("bad", ["directory", "not a database"])
def test_bad_db_path_gives_message(tmp_path, bad):
    path = tmp_path
    if bad == "not a database":
        path = tmp_path / "x.db"
        path.write_text("это не база " * 100, encoding="utf-8")
    with pytest.raises(SystemExit, match="Не удаётся открыть базу"):
        main(["--stats", "--db", str(path)])


def test_empty_input_files_are_reported_as_empty(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.txt").write_text("", encoding="utf-8")
    monkeypatch.setattr(file_handler, "INPUT_DIR", tmp_path)
    main(["--db", str(tmp_path / "t.db")])
    assert "текста в них нет" in capsys.readouterr().out


def test_utf16_file(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("id\ttext\n1\tкот\n", encoding="utf-16")
    assert file_handler.FileHandler.read_file(p) == "кот"
