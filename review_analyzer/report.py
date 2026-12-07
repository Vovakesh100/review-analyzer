"""Сводка по отзывам: то, что показывают консоль, база и веб-страница."""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from html import escape

from .complaints import Complaint, top_complaints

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
    complaints: list[Complaint]


def build_report(texts: list[str], classify: Classify) -> Report:
    reviews = [Review(text, label, score)
               for text, (label, score) in zip(texts, classify(texts), strict=True)]
    found = Counter(r.label for r in reviews)
    return Report(reviews=reviews, total=len(reviews), counts={label: found[label] for label in LABELS},
                  complaints=top_complaints([r.text for r in reviews if r.label == 'negative']))


COLORS = {'negative': '#c0392b', 'neutral': '#95a5a6', 'positive': '#27ae60'}

STYLE = """body{font:16px/1.5 system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#222}
.row{display:flex;gap:.75rem;align-items:center;margin:.4rem 0}.name{width:9rem;flex:none}
.track{flex:1;background:#eee;border-radius:4px}.bar{height:1rem;border-radius:4px}
.num{width:6rem;flex:none;text-align:right}blockquote{margin:.2rem 0 1rem;color:#555}"""


def _bar(name: str, value: int, maximum: int, label: str, color: str) -> str:
    width = 100 * value / maximum if maximum else 0
    return (f'<div class="row"><span class="name">{escape(name)}</span><span class="track">'
            f'<div class="bar" style="width:{width:.0f}%;background:{color}"></div></span>'
            f'<span class="num">{label}</span></div>')


def to_html(report: Report, source: str, summary: str = '') -> str:
    """Самодостаточная страница отчёта. Всё, что пришло извне, экранируется."""
    sentiment = ''.join(
        _bar(name, report.counts[key], report.total,
             f'{report.counts[key]} ({report.counts[key] / (report.total or 1):.0%})', COLORS[key])
        for key, name in LABELS.items())
    top = report.complaints[0].count if report.complaints else 0
    complaints = ''.join(
        _bar(c.word, c.count, top, str(c.count), COLORS['negative'])
        + f'<blockquote>{escape(c.example)}</blockquote>' for c in report.complaints
    ) or '<p>Жалоб не найдено.</p>'
    retelling = ('<h2>Пересказ нейросети</h2>'
                 f'<p style="white-space:pre-wrap">{escape(summary)}</p>') if summary else ''
    return (f'<!doctype html><html lang="ru"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Отзывы: {escape(source)}</title><style>{STYLE}</style>'
            f'<h1>Отзывы: {escape(source)}</h1><p>Всего: {report.total}</p><h2>Тональность</h2>{sentiment}'
            f'{retelling}<h2>На что жалуются</h2>{complaints}</html>')
