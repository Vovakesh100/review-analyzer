import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.analysis.char_stats import CharStats
from src.analysis.frequency import FrequencyAnalyzer
from src.analysis.morphology import analyze
from src.analysis.ngrams import NgramAnalyzer
from src.analysis.semantic import SemanticAnalyzer
from src.analysis.word_stats import WordStats
from src.core import storage
from src.core.config import DB_DIR, IGNORE_DIGITS, IGNORE_PUNCTUATION, REPORTS_DIR, TOP_N
from src.core.file_handler import FileHandler
from src.visualization.plotter import Plotter


def _non_empty(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError('пустое значение')
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='ДАЗУ — символьный и текстовый анализ файлов из data/input/'
    )
    parser.add_argument(
        '--top', type=int, default=TOP_N, metavar='N',
        help=f'Кол-во символов/слов в топ (по умолчанию {TOP_N})'
    )
    parser.add_argument(
        '--ngram', type=int, default=2, choices=[2, 3],
        help='Размер n-граммы для анализа биграмм/триграмм (по умолчанию 2)'
    )
    parser.add_argument(
        '--no-digits', action='store_true', default=IGNORE_DIGITS,
        help='Не учитывать цифры при подсчёте символов'
    )
    parser.add_argument(
        '--no-punct', action='store_true', default=IGNORE_PUNCTUATION,
        help='Не учитывать знаки препинания при подсчёте символов'
    )
    parser.add_argument(
        '--semantic', action='store_true',
        help='Запустить интерактивный семантический анализ слов после основного анализа'
    )
    db = parser.add_argument_group('Запросы к базе (без анализа)')
    db.add_argument('--search-lemma', metavar='LEMMA', type=_non_empty, help='Найти слова по начальной форме')
    db.add_argument('--show-contexts', metavar='WORD', type=_non_empty,
                    help='Показать соседние слова для каждого вхождения')
    db.add_argument('--stats', action='store_true', help='Статистика по всей базе')
    db.add_argument('--list-docs', action='store_true', help='Список документов в базе')
    parser.add_argument('--db', type=Path, default=DB_DIR / 'word_library.db',
                        metavar='PATH', help='Файл базы SQLite')
    return parser.parse_args(argv)


def _separator(char='=', width=70):
    print(char * width)


def _header(title: str, width=70):
    _separator()
    print(title.center(width))
    _separator()


def _print_rows(rows: list, line, limit: int = 20):
    print(f'Найдено: {len(rows)}')
    for row in rows[:limit]:
        print('  ' + line(row))


def run_query(args: argparse.Namespace):
    documents = storage.get_all_documents(db_path=args.db)
    if not documents:
        print('База пуста. Сначала запустите анализ: python -m src.main')
        return

    if args.list_docs:
        for d in documents:
            print(f'  {d["filename"]}: {d["total_words"]:,} слов, {d["created_at"]}')
    if args.stats:
        print(f'Документов: {len(documents)}, слов: {sum(d["total_words"] for d in documents):,}')
        _header('ТОП СЛОВ (без служебных)')
        for w in storage.get_top_words(n=args.top, db_path=args.db):
            print(f'  {w["lemma"]:<20} {w["freq"]:>8}  {w["pct"]}%')
        _header('ЧАСТИ РЕЧИ')
        for pos, count in storage.get_pos_distribution(db_path=args.db).items():
            print(f'  {Plotter.POS_NAMES.get(pos, pos):<20} {count:>8}')
    if args.search_lemma:
        _print_rows(storage.search_by_lemma(args.search_lemma, db_path=args.db),
                    lambda r: f'{r["surface_form"]} → {r["lemma"]} ({r["pos"]}), {r["filename"]}')
    if args.show_contexts:
        _print_rows(storage.get_word_contexts(args.show_contexts, db_path=args.db),
                    lambda r: f'{r["filename"]}: {r["surface_form"]} ({r["pos"]}) | '
                              f'рядом: {", ".join(r["context_window"])}')


@dataclass
class Analysis:
    """Всё, что посчитано по текстам: из этого строятся вывод, графики и отчёты."""
    texts: dict[str, str]
    top_n: int
    ngram: int
    chars: CharStats
    summary: dict[str, Any]
    top_chars: list[tuple[str, float]]
    other_chars: list[tuple[str, float]]
    per_file_top: dict[str, list[tuple[str, float]]]
    words: WordStats
    top_words: list[tuple[str, float]]
    ngrams: NgramAnalyzer
    top_ngrams: list[tuple[str, float]]
    pos: Counter


def _load_texts() -> dict[str, str]:
    print('\n[1] Загрузка файлов из data/input/ ...')
    texts = FileHandler.load_all_texts()

    if not texts:
        if FileHandler.get_files():
            print('  Файлы в data/input/ есть, но текста в них нет')
        else:
            print('  Файлы не найдены в папке data/input/')
            print('  Добавьте .txt, .json или .csv файлы в эту папку')
        return texts

    print(f'  Найдено файлов: {len(texts)}')
    for filename, text in texts.items():
        print(f'    - {filename} ({len(text):,} символов)')
    return texts


def _save_morphology(texts: dict[str, str], top_n: int, db_path: Path) -> Counter:
    """Разбирает каждый файл по частям речи, сохраняет в базу, возвращает сумму по частям речи."""
    pos_dist: Counter = Counter()
    for filename, text in texts.items():
        result = analyze(text, top_n=top_n)
        pos_dist.update(result.pos_distribution)
        storage.save_document(
            filename,
            {'created_at': datetime.now().isoformat(timespec='seconds'),
             'total_words': result.total_words, 'unique_words': result.unique_words,
             'total_chars': result.total_chars, 'total_sentences': result.total_sentences},
            result.tokens, result.bigrams, result.trigrams, result.homonyms,
            db_path=db_path,
        )
        print(f'  - {filename}: неоднозначных слов разобрано: {len(result.homonyms):,}')
    return pos_dist


def _analyze_texts(texts: dict[str, str], args: argparse.Namespace) -> Analysis:
    def char_stats() -> CharStats:
        return CharStats(n_gram_size=1, ignore_digits=args.no_digits, ignore_punct=args.no_punct)

    print('\n[2] Символьный анализ (все файлы суммарно) ...')
    chars = char_stats()
    for text in texts.values():
        chars.process_text(text)
    freq_analyzer = FrequencyAnalyzer(chars)
    summary = freq_analyzer.get_summary(args.top)
    top_chars, other_chars = freq_analyzer.split_top_and_others(args.top)

    step = 3
    per_file_top: dict = {}
    if len(texts) > 1:
        print(f'\n[{step}] Символьный анализ по каждому файлу отдельно ...')
        for filename, text in texts.items():
            s = char_stats()
            s.process_text(text)
            per_file_top[filename] = FrequencyAnalyzer(s).get_sorted_frequencies()[:args.top]
            print(f'  - {filename}: {s.unique_chars} уникальных символов')
        step += 1

    print(f'\n[{step}] {"Биграммный" if args.ngram == 2 else "Триграммный"} анализ (n={args.ngram}) ...')
    ngrams = NgramAnalyzer(n=args.ngram)
    for text in texts.values():
        ngrams.process_text(text)

    print(f'\n[{step + 1}] Анализ слов ...')
    words = WordStats()
    for text in texts.values():
        words.process_text(text)

    print(f'\n[{step + 2}] Морфологический анализ и сохранение в базу ...')
    pos = _save_morphology(texts, args.top, args.db)

    return Analysis(
        texts=texts, top_n=args.top, ngram=args.ngram,
        chars=chars, summary=summary, top_chars=top_chars, other_chars=other_chars,
        per_file_top=per_file_top,
        words=words, top_words=words.get_top(args.top),
        ngrams=ngrams, top_ngrams=ngrams.get_top(args.top),
        pos=pos,
    )


def _table(title: str, name: str, width: int, rows: list[tuple[str, float, int]]):
    print(f'\n{title:^70}')
    _separator('-')
    print(f'  {"№":<4} {name:<{width}} {"Частота (%)":<15} {"Количество"}')
    _separator('-')
    for i, (item, freq, count) in enumerate(rows, 1):
        print(f'  {i:<4} {item:<{width}} {freq:<15.4f} {count}')


def _print_statistics(a: Analysis):
    _header('СТАТИСТИКА')

    print('\n  Общая информация:')
    print(f'    Всего символов     : {a.chars.total_chars:,}')
    print(f'    Уникальных символов: {a.chars.unique_chars}')
    print(f'    Всего слов         : {a.words.total_words:,}')
    print(f'    Уникальных слов    : {a.words.unique_words}')
    print(f'    Топ-{a.top_n} символов занимают : {a.summary["top_10_total_percent"]}%')
    print(f'    Остальных ({a.summary["others_count"]} шт.): {a.summary["others_total_percent"]}%')

    _table(f'ТОП-{a.top_n} СИМВОЛОВ', 'Символ', 10,
           [(repr(Plotter._display_char(c)), f, a.chars.stats[c]) for c, f in a.top_chars])
    if a.top_words:
        _table(f'ТОП-{a.top_n} СЛОВ', 'Слово', 20,
               [(w, f, a.words.counter[w]) for w, f in a.top_words])
    if a.top_ngrams:
        label = 'БИГРАММЫ' if a.ngram == 2 else 'ТРИГРАММЫ'
        _table(f'ТОП-{a.top_n} {label}', 'N-грамма', 15,
               [(repr(ng), f, a.ngrams.counter[ng]) for ng, f in a.top_ngrams])

    if a.pos:
        print(f'\n{"ЧАСТИ РЕЧИ":^70}')
        _separator('-')
        for pos, count in a.pos.most_common():
            print(f'  {Plotter.POS_NAMES.get(pos, pos):<20} {count:>10,}')


def _chart(label: str, path: Path | None):
    if path:
        print(f'  {label:<29}: {path.name}')


def _make_charts(a: Analysis):
    _header('ВИЗУАЛИЗАЦИЯ')
    print()

    _chart(f'Диаграмма топ-{a.top_n} символов ', Plotter.create_top_n_chart(a.top_chars))
    if a.other_chars:
        _chart('Диаграмма остальных символов', Plotter.create_others_chart(a.other_chars))
    _chart('Сравнительная (pie chart)', Plotter.create_comparison_chart(a.top_chars, a.other_chars))
    if a.ngram == 2 and a.ngrams.total > 0:
        chars_list, matrix = a.ngrams.get_matrix(top_chars=20)
        _chart('Тепловая карта биграмм', Plotter.create_bigram_heatmap(chars_list, matrix))
    if len(a.texts) > 1 and a.per_file_top:
        _chart('Сравнение по файлам', Plotter.create_per_file_comparison(a.per_file_top))
    if a.top_words:
        _chart('Частота слов', Plotter.create_word_frequency_chart(a.top_words))
    if a.pos:
        _chart('Части речи', Plotter.create_pos_chart(a.pos))


def _build_report(a: Analysis, args: argparse.Namespace) -> dict[str, Any]:
    return {
        'timestamp': datetime.now().isoformat(),
        'files_processed': list(a.texts.keys()),
        'settings': {
            'top_n': a.top_n,
            'ngram_size': a.ngram,
            'ignore_digits': args.no_digits,
            'ignore_punct': args.no_punct,
        },
        'char_stats': {
            'total_chars': a.chars.total_chars,
            'unique_chars': a.chars.unique_chars,
            'top_n_total_percent': a.summary['top_10_total_percent'],
            'others_count': a.summary['others_count'],
            'others_total_percent': a.summary['others_total_percent'],
        },
        'word_stats': {
            'total_words': a.words.total_words,
            'unique_words': a.words.unique_words,
        },
        'pos_distribution': dict(a.pos),
        'top_chars': [
            {'rank': i, 'char': c, 'display': Plotter._display_char(c),
             'frequency_percent': f, 'count': a.chars.stats[c]}
            for i, (c, f) in enumerate(a.top_chars, 1)
        ],
        'top_words': [
            {'rank': i, 'word': w, 'frequency_percent': f, 'count': a.words.counter[w]}
            for i, (w, f) in enumerate(a.top_words, 1)
        ],
        'top_ngrams': [
            {'rank': i, 'ngram': ng, 'frequency_percent': f, 'count': a.ngrams.counter[ng]}
            for i, (ng, f) in enumerate(a.top_ngrams, 1)
        ],
    }


def _save_reports(report: dict[str, Any]):
    _header('СОХРАНЕНИЕ ОТЧЕТА')
    print()

    report_path = REPORTS_DIR / 'analysis_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'  Полный отчет (JSON) : {report_path.name}')

    csv_path = REPORTS_DIR / 'frequencies.csv'
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Тип', 'Ранг', 'Элемент', 'Отображение', 'Частота (%)', 'Количество'])
        for kind, key, element, display in (('символ', 'top_chars', 'char', 'display'),
                                            ('слово', 'top_words', 'word', 'word'),
                                            ('n-грамма', 'top_ngrams', 'ngram', 'ngram')):
            for item in report[key]:
                writer.writerow([kind, item['rank'], item[element], item[display],
                                 item['frequency_percent'], item['count']])
    print(f'  CSV таблица         : {csv_path.name}')


def _offer_semantic(texts: dict[str, str], forced: bool):
    if forced:
        SemanticAnalyzer(texts).interactive_loop()
        return
    try:
        answer = input('  Хотите проанализировать значение слов? [y/N]: ').strip().lower()
        if answer in ('y', 'д', 'да', 'yes'):
            SemanticAnalyzer(texts).interactive_loop()
    except (EOFError, KeyboardInterrupt):
        pass


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    try:
        storage.init_db(args.db)
    except (sqlite3.Error, OSError) as e:
        sys.exit(f'Не удаётся открыть базу {args.db}: {e}')
    if args.stats or args.list_docs or args.search_lemma or args.show_contexts:
        run_query(args)
        return

    _header('СИСТЕМА РАСПОЗНАВАНИЯ ТЕКСТА (ИС ДАЗУ)')
    print('Уровень 1: Символьный анализ'.center(70))
    _separator()

    texts = _load_texts()
    if not texts:
        return

    analysis = _analyze_texts(texts, args)
    _print_statistics(analysis)
    _make_charts(analysis)
    _save_reports(_build_report(analysis, args))

    _separator()
    print('АНАЛИЗ ЗАВЕРШЕН УСПЕШНО!'.center(70))
    _separator()
    print()

    _offer_semantic(texts, args.semantic)


if __name__ == '__main__':
    main()
