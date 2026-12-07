"""Сводка по отзывам: то, что показывают консоль, база и веб-страница."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

LABELS = {'negative': 'Отрицательные', 'neutral': 'Нейтральные', 'positive': 'Положительные'}

Classify = Callable[[list[str]], list[tuple[str, float]]]


@dataclass
class Review:
    text: str
    label: str
    score: float


@dataclass
class Report:
    reviews: list[Review]
    total: int
    counts: dict[str, int]


def build_report(texts: list[str], classify: Classify) -> Report:
    reviews = [Review(text, label, score)
               for text, (label, score) in zip(texts, classify(texts), strict=True)]
    found = Counter(r.label for r in reviews)
    return Report(reviews=reviews, total=len(reviews), counts={label: found[label] for label in LABELS})
