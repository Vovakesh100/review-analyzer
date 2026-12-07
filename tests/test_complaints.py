from review_analyzer.complaints import top_complaints
from review_analyzer.report import build_report, to_html


def test_counts_reviews_not_repetitions():
    [first, *_] = top_complaints(["Доставка, доставка и ещё раз доставка!", "Курьер молчал", "Курьера нет"])
    assert (first.word, first.count) == ("курьер", 2)


def test_gives_an_example_and_skips_generic_words():
    found = {c.word: c for c in top_complaints(["В этот раз доставку ждали весь день"])}
    assert list(found) == ["доставка"]
    assert found["доставка"].example == "В этот раз доставку ждали весь день"


def test_no_negative_reviews():
    assert top_complaints([]) == []


def fake_classify(texts):
    return [("negative" if "плох" in t.lower() else "positive", 0.9) for t in texts]


def test_report_has_complaints_only_from_negative():
    report = build_report(["Плохая упаковка", "Хорошая упаковка", "Хороший курьер"], fake_classify)
    assert [(c.word, c.count) for c in report.complaints] == [("упаковка", 1)]


def test_html_escapes_review_text():
    html = to_html(build_report(["Плохо <script>alert(1)</script> сервис"], fake_classify), "<a>.csv")
    assert "<script>" not in html and "<a>.csv" not in html
    assert "&lt;script&gt;" in html and "Отрицательные" in html


def test_html_for_report_without_complaints():
    assert "Жалоб не найдено" in to_html(build_report(["Хорошо"], fake_classify), "a.csv")


def test_money_is_named_correctly():
    assert "деньги" in [c.word for c in top_complaints(["Деньги не вернули"])]
