from collections import Counter
from typing import List, Tuple

import numpy as np


class NgramAnalyzer:
    """
    Анализ n-грамм (биграммы, триграммы).

    Биграммы (n=2) — пары символов, идущих подряд: 'пр', 'ри', 'им', ...
    Триграммы (n=3) — тройки символов: 'при', 'рим', 'име', ...

    Биграммный анализ также поддерживает тепловую карту переходов:
    какой символ за каким чаще всего следует.
    """

    def __init__(self, n: int = 2):
        if n < 2:
            raise ValueError("Размер n-граммы должен быть >= 2")
        self.n = n
        self.counter: Counter = Counter()
        self.total: int = 0

    def process_text(self, text: str) -> None:
        text = text.lower()
        ngrams = [text[i:i + self.n] for i in range(len(text) - self.n + 1)]
        self.counter.update(ngrams)
        self.total += len(ngrams)

    def get_top(self, top_n: int = 10) -> List[Tuple[str, float]]:
        """Топ-N n-грамм с частотой в процентах"""
        if self.total == 0:
            return []
        return [
            (ngram, round((count / self.total) * 100, 4))
            for ngram, count in self.counter.most_common(top_n)
        ]

    def get_matrix(self, top_chars: int = 20) -> Tuple[List[str], np.ndarray]:
        """
        Матрица переходов для биграмм (только n=2).
        Строка — текущий символ, столбец — следующий.
        Ограничивается top_chars наиболее частыми символами.
        """
        if self.n != 2:
            raise ValueError("Матрица переходов доступна только для биграмм (n=2)")

        # Собираем частоты отдельных символов
        char_counts: Counter = Counter()
        for ngram, count in self.counter.items():
            char_counts[ngram[0]] += count
            char_counts[ngram[1]] += count

        chars = sorted(c for c, _ in char_counts.most_common(top_chars))
        idx = {c: i for i, c in enumerate(chars)}
        size = len(chars)

        matrix = np.zeros((size, size), dtype=int)
        for ngram, count in self.counter.items():
            c1, c2 = ngram[0], ngram[1]
            if c1 in idx and c2 in idx:
                matrix[idx[c1]][idx[c2]] += count

        return chars, matrix

    def reset(self) -> None:
        self.counter = Counter()
        self.total = 0