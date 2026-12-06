import re
from collections import Counter
from typing import List, Tuple, Dict


class WordStats:
    """Статистический анализ слов (частота, уникальность)"""

    # Слова из русских и латинских букв
    WORD_PATTERN = re.compile(r'[а-яёa-z]+', re.IGNORECASE)

    def __init__(self):
        self.counter: Counter = Counter()
        self.total_words: int = 0

    @property
    def unique_words(self) -> int:
        return len(self.counter)


    def process_text(self, text: str) -> None:
        words = self.WORD_PATTERN.findall(text.lower())
        self.counter.update(words)
        self.total_words += len(words)

    def get_top(self, n: int = 10) -> List[Tuple[str, float]]:
        """Вернуть топ-N слов с частотой в процентах"""
        if self.total_words == 0:
            return []
        return [
            (word, round((count / self.total_words) * 100, 4))
            for word, count in self.counter.most_common(n)
        ]

    def get_frequencies(self) -> Dict[str, float]:
        if self.total_words == 0:
            return {}
        return {
            word: round((count / self.total_words) * 100, 4)
            for word, count in self.counter.items()
        }

    def reset(self) -> None:
        self.counter = Counter()
        self.total_words = 0