from src.analysis.morphology import analyze
from src.core import storage
from src.core.file_handler import FileHandler
from src.main import main


def test_csv_text_column_with_bom(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("id,text\n1,кот\n2,пес\n", encoding="utf-8-sig")
    assert FileHandler.read_file(p) == "кот\nпес"


def test_query_empty_db(tmp_path, capsys):
    main(["--stats", "--db", str(tmp_path / "new.db")])
    assert "База пуста" in capsys.readouterr().out


def test_queries_ignore_cyrillic_case(tmp_path, capsys):
    db = tmp_path / "t.db"
    r = analyze("Коты спят")
    storage.save_document("a", {}, r.tokens, r.bigrams, r.trigrams, r.homonyms, db_path=db)
    main(["--show-contexts", "коты", "--db", str(db)])
    main(["--search-lemma", "Кот", "--db", str(db)])
    assert capsys.readouterr().out.count("Найдено: 1") == 2
