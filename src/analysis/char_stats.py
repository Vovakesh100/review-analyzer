import string
from typing import Dict, List
from collections import Counter

from src.core.config import IGNORE_DIGITS, IGNORE_PUNCTUATION


class CharStats:
    """Статистический анализ символов"""

    def __init__(self, n_gram_size: int = 1,
                 ignore_digits: bool = IGNORE_DIGITS,
                 ignore_punct: bool = IGNORE_PUNCTUATION):
        self.n_gram_size = n_gram_size
        self._ignore_digits = ignore_digits
        self._ignore_punct = ignore_punct
        self.stats: Counter = Counter()
        self.total_chars: int = 0

    @property
    def unique_chars(self) -> int:
        return len(self.stats)

    def process_text(self, text: str) -> None:
        cleaned = self._preprocess(text)
        ngrams = self._create_n_grams(cleaned)
        self.stats.update(ngrams)
        self.total_chars += len(ngrams)

    def _preprocess(self, text: str) -> str:
        text = text.lower()
        if self._ignore_digits:
            text = ''.join(c for c in text if not c.isdigit())
        if self._ignore_punct:
            # string.punctuation не включает пробел, \n, \t — они всегда считаются
            text = ''.join(c for c in text if c not in string.punctuation)
        return text

    def _create_n_grams(self, text: str) -> List[str]:
        if self.n_gram_size == 1:
            return list(text)
        return [text[i:i + self.n_gram_size] for i in range(len(text) - self.n_gram_size + 1)]

    def get_statistics(self) -> Dict:
        return {
            'total_chars': self.total_chars,
            'unique_chars': self.unique_chars,
            'counts': dict(self.stats),
        }

    def reset(self) -> None:
        self.stats = Counter()
        self.total_chars = 0