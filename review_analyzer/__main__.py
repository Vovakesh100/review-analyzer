"""Консоль: python -m review_analyzer отзывы.csv"""

import argparse
import sqlite3
import sys
from pathlib import Path

from . import llm, storage
from .report import LABELS, Report, build_report, to_html
from .reviews import read_reviews
from .sentiment import classify


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog='review_analyzer', description='Анализ отзывов из CSV')
    parser.add_argument('file', type=Path, nargs='?', help='CSV-файл с отзывами')
    parser.add_argument('--db', type=Path, default=Path('data/history.db'), help='файл истории')
    parser.add_argument('--html', type=Path, metavar='ФАЙЛ', help='сохранить отчёт страницей')
    parser.add_argument('--summary', action='store_true',
                        help='пересказать жалобы нейросетью (отзывы уйдут внешнему сервису)')
    parser.add_argument('--history', action='store_true', help='показать прошлые разборы')
    args = parser.parse_args(argv)
    if not args.file and not args.history:
        parser.error('укажите CSV-файл или --history')
    return args


def _summary(report: Report) -> str:
    """Пересказ — дополнение: если он не получился, остальной отчёт всё равно нужен."""
    negative = [r.text for r in report.reviews if r.label == 'negative']
    if not negative:
        print('Пересказывать нечего: отрицательных отзывов нет')
        return ''
    llm.load_env()
    try:
        provider, text = llm.summarize(negative)
    except llm.LLMError as e:
        print(f'Пересказ не получен: {e}')
        return ''
    print(f'\nПересказ ({provider}):\n{text}\n')
    return text


def run(args: argparse.Namespace) -> None:
    if args.history:
        runs = storage.history(args.db)
        if not runs:
            print('История пуста')
        for run_ in runs:
            print(f'{run_["created_at"]}  {run_["source"]}: всего {run_["total"]}, '
                  f'отрицательных {run_["negative"]}, положительных {run_["positive"]}')
        return

    texts = read_reviews(args.file.read_bytes())
    if not texts:
        raise ValueError(f'в файле {args.file} нет отзывов')
    report = build_report(texts, classify)
    storage.save(args.db, args.file.name, report)

    print(f'Отзывов: {report.total}')
    for label, name in LABELS.items():
        print(f'  {name}: {report.counts[label]} ({report.counts[label] / report.total:.0%})')
    if report.complaints:
        print('Чаще всего в жалобах:')
        for c in report.complaints:
            print(f'  {c.word}: {c.count}')
    summary = _summary(report) if args.summary else ''
    if args.html:
        args.html.write_text(to_html(report, args.file.name, summary), encoding='utf-8')
        print(f'Отчёт: {args.html}')


def main(argv: list[str] | None = None) -> None:
    try:
        run(parse_args(argv))
    except (OSError, ValueError, sqlite3.Error) as e:
        sys.exit(f'Ошибка: {e}')


if __name__ == '__main__':
    main()
