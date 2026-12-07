import time

import review_analyzer.morphology as m
from review_analyzer.morphology import analyze


def test_lemma():
    assert [t.lemma for t in analyze("коты спят").tokens] == ["кот", "спать"]


def test_preposition_before_gives_noun():
    assert analyze("из стали").tokens[1].pos == "NOUN"


def test_following_word_is_not_treated_as_preceding():
    assert analyze("стали на путь").tokens[0].pos == "VERB"


def test_empty_and_punctuation_only():
    for text in ("", "?!... —"):
        assert analyze(text).total_words == 0


def test_english_without_nltk(monkeypatch):
    monkeypatch.setattr(m, "_NLTK_AVAILABLE", False)
    assert m.analyze("Cats").tokens[0].lemma == "cats"


def test_english_with_missing_dictionaries(monkeypatch):
    class Broken:
        def lemmatize(self, *a, **k):
            raise LookupError("wordnet")

    monkeypatch.setattr(m, "_LEMMATIZER_EN", Broken())
    monkeypatch.setattr(m, "_NLTK_AVAILABLE", True)
    assert m.analyze("Cats").tokens[0].lemma == "cats"


def test_large_text_is_fast():
    start = time.time()
    analyze("мама мыла раму . " * 20000)
    assert time.time() - start < 10
