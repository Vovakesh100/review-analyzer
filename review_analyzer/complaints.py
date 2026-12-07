"""Частые жалобы: на какие предметы ругаются в отрицательных отзывах."""

from collections import Counter
from dataclasses import dataclass

from .morphology import analyze

# существительные, которые есть в любой жалобе и ничего не сообщают
GENERIC = {'раз', 'день', 'неделя', 'месяц', 'год', 'час', 'время', 'это', 'всё', 'все', 'раза', 'штука',
           'момент', 'вообще', 'итог', 'человек'}

# словарь считает «деньги» формой редкого слова «деньга»
FIXED = {'деньга': 'деньги'}


@dataclass
class Complaint:
    word: str
    count: int      # в скольких отзывах встретилось
    example: str


def top_complaints(reviews: list[str], limit: int = 10) -> list[Complaint]:
    counts: Counter[str] = Counter()
    examples: dict[str, str] = {}
    for review in reviews:
        # множество: отзыв, повторивший слово трижды, всё равно один голос
        nouns = {FIXED.get(t.lemma, t.lemma) for t in analyze(review).tokens
                 if t.pos == 'NOUN' and not t.is_stopword and t.lemma not in GENERIC and len(t.lemma) > 2}
        for noun in sorted(nouns):
            counts[noun] += 1
            examples.setdefault(noun, review)
    return [Complaint(word, count, examples[word]) for word, count in counts.most_common(limit)]
