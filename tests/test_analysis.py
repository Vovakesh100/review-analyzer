"""
Тесты для модулей анализа.
Запуск: python -m pytest tests/ -v
"""
import pytest

from src.analysis.char_stats import CharStats
from src.analysis.frequency import FrequencyAnalyzer
from src.analysis.ngrams import NgramAnalyzer
from src.analysis.word_stats import WordStats

# ── CharStats ─────────────────────────────────────────────────────────────

class TestCharStats:
    def test_total_chars(self):
        s = CharStats()
        s.process_text("abc")
        assert s.total_chars == 3

    def test_counts(self):
        s = CharStats()
        s.process_text("aab")
        assert s.stats['a'] == 2
        assert s.stats['b'] == 1

    def test_lowercase(self):
        s = CharStats()
        s.process_text("AaBb")
        assert s.stats['a'] == 2
        assert s.stats['b'] == 2

    def test_spaces_counted(self):
        """Пробелы и переносы строк должны учитываться"""
        s = CharStats()
        s.process_text("a b\nc")
        assert s.stats[' '] == 1
        assert s.stats['\n'] == 1

    def test_ignore_digits(self):
        s = CharStats(ignore_digits=True)
        s.process_text("a1b2c3")
        assert '1' not in s.stats
        assert s.stats['a'] == 1

    def test_ignore_punctuation(self):
        s = CharStats(ignore_punct=True)
        s.process_text("hello, world!")
        assert ',' not in s.stats
        assert '!' not in s.stats
        assert s.stats[' '] == 1  # пробел остаётся

    def test_unique_chars(self):
        s = CharStats()
        s.process_text("aab")
        assert s.unique_chars == 2

    def test_accumulates_multiple_texts(self):
        s = CharStats()
        s.process_text("ab")
        s.process_text("ab")
        assert s.total_chars == 4
        assert s.stats['a'] == 2

    def test_reset(self):
        s = CharStats()
        s.process_text("abc")
        s.reset()
        assert s.total_chars == 0
        assert s.unique_chars == 0

    def test_bigrams(self):
        s = CharStats(n_gram_size=2)
        s.process_text("abc")
        assert s.stats['ab'] == 1
        assert s.stats['bc'] == 1
        assert s.total_chars == 2


# ── FrequencyAnalyzer ─────────────────────────────────────────────────────

class TestFrequencyAnalyzer:
    def _make(self, text: str) -> FrequencyAnalyzer:
        s = CharStats()
        s.process_text(text)
        return FrequencyAnalyzer(s)

    def test_frequencies_sum_to_100(self):
        fa = self._make("aaabbc")
        freqs = fa.calculate_frequencies()
        total = sum(freqs.values())
        assert abs(total - 100.0) < 0.01

    def test_sorted_order(self):
        fa = self._make("aaab")
        sorted_f = fa.get_sorted_frequencies()
        assert sorted_f[0][0] == 'a'
        assert sorted_f[1][0] == 'b'

    def test_split_top_and_others(self):
        fa = self._make("abcdefghij")  # 10 уникальных символов
        top, others = fa.split_top_and_others(3)
        assert len(top) == 3
        assert len(others) == 7

    def test_empty_text(self):
        fa = self._make("")
        assert fa.calculate_frequencies() == {}


# ── NgramAnalyzer ─────────────────────────────────────────────────────────

class TestNgramAnalyzer:
    def test_bigrams_count(self):
        na = NgramAnalyzer(n=2)
        na.process_text("abc")
        assert na.total == 2
        assert na.counter['ab'] == 1
        assert na.counter['bc'] == 1

    def test_trigrams_count(self):
        na = NgramAnalyzer(n=3)
        na.process_text("abcd")
        assert na.total == 2
        assert na.counter['abc'] == 1
        assert na.counter['bcd'] == 1

    def test_get_top(self):
        na = NgramAnalyzer(n=2)
        na.process_text("ababab")
        top = na.get_top(1)
        assert top[0][0] == 'ab'

    def test_get_matrix_shape(self):
        na = NgramAnalyzer(n=2)
        na.process_text("abcabc")
        chars, matrix = na.get_matrix(top_chars=10)
        assert matrix.shape == (len(chars), len(chars))

    def test_invalid_n(self):
        with pytest.raises(ValueError):
            NgramAnalyzer(n=1)

    def test_matrix_only_for_bigrams(self):
        na = NgramAnalyzer(n=3)
        na.process_text("abcdef")
        with pytest.raises(ValueError):
            na.get_matrix()

    def test_reset(self):
        na = NgramAnalyzer(n=2)
        na.process_text("abc")
        na.reset()
        assert na.total == 0


# ── WordStats ─────────────────────────────────────────────────────────────

class TestWordStats:
    def test_word_count(self):
        ws = WordStats()
        ws.process_text("hello world hello")
        assert ws.total_words == 3
        assert ws.counter['hello'] == 2

    def test_case_insensitive(self):
        ws = WordStats()
        ws.process_text("Hello HELLO hello")
        assert ws.counter['hello'] == 3

    def test_unique_words(self):
        ws = WordStats()
        ws.process_text("one two three")
        assert ws.unique_words == 3

    def test_russian_words(self):
        ws = WordStats()
        ws.process_text("привет мир привет")
        assert ws.counter['привет'] == 2

    def test_get_top(self):
        ws = WordStats()
        ws.process_text("a a a b b c")
        top = ws.get_top(2)
        assert top[0][0] == 'a'
        assert top[1][0] == 'b'

    def test_frequencies_positive(self):
        ws = WordStats()
        ws.process_text("hello world")
        freqs = ws.get_frequencies()
        assert all(v > 0 for v in freqs.values())

    def test_reset(self):
        ws = WordStats()
        ws.process_text("abc")
        ws.reset()
        assert ws.total_words == 0
        assert ws.unique_words == 0
