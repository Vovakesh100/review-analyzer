import pytest

from review_analyzer import storage
from review_analyzer.__main__ import main
from review_analyzer.report import build_report


def fake_classify(texts):
    return [("negative" if "плох" in t.lower() else "positive", 0.9) for t in texts]


def test_report_counts_labels():
    report = build_report(["Плохо", "Хорошо", "Плохая еда"], fake_classify)
    assert report.total == 3
    assert report.counts == {"negative": 2, "neutral": 0, "positive": 1}
    assert [r.label for r in report.reviews] == ["negative", "positive", "negative"]


def test_history_replaces_same_source(tmp_path):
    db = tmp_path / "h.db"
    storage.save(db, "a.csv", build_report(["Плохо", "Хорошо"], fake_classify))
    storage.save(db, "a.csv", build_report(["Хорошо"], fake_classify))
    [run] = storage.history(db)
    assert (run["source"], run["total"], run["negative"], run["positive"]) == ("a.csv", 1, 0, 1)


def test_cli_prints_counts_and_saves(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("review_analyzer.__main__.classify", fake_classify)
    csv_file = tmp_path / "r.csv"
    csv_file.write_text("text\nПлохо\nХорошо\n", encoding="utf-8")
    db = tmp_path / "h.db"
    main([str(csv_file), "--db", str(db)])
    assert "Отрицательные: 1" in capsys.readouterr().out
    assert storage.history(db)[0]["total"] == 2


@pytest.mark.parametrize("content", [None, "text\n"])
def test_cli_explains_bad_input(tmp_path, content):
    path = tmp_path / "r.csv"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main([str(path), "--db", str(tmp_path / "h.db")])
    assert str(error.value).startswith("Ошибка:")
