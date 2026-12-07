import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from src.core import storage
from src.core.file_handler import FileHandler
from src.core.config import DB_DIR, REPORTS_DIR, TOP_N, IGNORE_DIGITS, IGNORE_PUNCTUATION
from src.analysis.char_stats import CharStats
from src.analysis.frequency import FrequencyAnalyzer
from src.analysis.ngrams import NgramAnalyzer
from src.analysis.word_stats import WordStats
from src.analysis.morphology import analyze
from src.analysis.semantic import SemanticAnalyzer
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
    db.add_argument('--show-contexts', metavar='WORD', type=_non_empty, help='Показать соседние слова для каждого вхождения')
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


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    try:
        storage.init_db(args.db)
    except (sqlite3.Error, OSError) as e:
        sys.exit(f'Не удаётся открыть базу {args.db}: {e}')
    if args.stats or args.list_docs or args.search_lemma or args.show_contexts:
        run_query(args)
        return
    top_n_count = args.top

    _header('СИСТЕМА РАСПОЗНАВАНИЯ ТЕКСТА (ИС ДАЗУ)')
    print('Уровень 1: Символьный анализ'.center(70))
    _separator()

    # ── 1. Загрузка файлов ────────────────────────────────────────────────
    print('\n[1] Загрузка файлов из data/input/ ...')
    texts = FileHandler.load_all_texts()

    if not texts:
        if FileHandler.get_files():
            print('  Файлы в data/input/ есть, но текста в них нет')
        else:
            print('  Файлы не найдены в папке data/input/')
            print('  Добавьте .txt, .json или .csv файлы в эту папку')
        return

    print(f'  Найдено файлов: {len(texts)}')
    for filename, text in texts.items():
        print(f'    - {filename} ({len(text):,} символов)')

    # ── 2. Символьный анализ (суммарный) ──────────────────────────────────
    print('\n[2] Символьный анализ (все файлы суммарно) ...')
    stats = CharStats(n_gram_size=1,
                      ignore_digits=args.no_digits,
                      ignore_punct=args.no_punct)
    for text in texts.values():
        stats.process_text(text)

    freq_analyzer = FrequencyAnalyzer(stats)
    summary = freq_analyzer.get_summary(top_n_count)
    top_chars, others = freq_analyzer.split_top_and_others(top_n_count)

    # ── 3. Символьный анализ по отдельным файлам ─────────────────────────
    per_file_top: dict = {}
    if len(texts) > 1:
        print('\n[3] Символьный анализ по каждому файлу отдельно ...')
        for filename, text in texts.items():
            s = CharStats(n_gram_size=1,
                          ignore_digits=args.no_digits,
                          ignore_punct=args.no_punct)
            s.process_text(text)
            fa = FrequencyAnalyzer(s)
            per_file_top[filename] = fa.get_sorted_frequencies()[:top_n_count]
            print(f'  - {filename}: {s.unique_chars} уникальных символов')

    # ── 4. Биграммный / триграммный анализ ────────────────────────────────
    print(f'\n[{"3" if len(texts) == 1 else "4"}] '
          f'{"Биграммный" if args.ngram == 2 else "Триграммный"} анализ (n={args.ngram}) ...')
    ngram_analyzer = NgramAnalyzer(n=args.ngram)
    for text in texts.values():
        ngram_analyzer.process_text(text)
    top_ngrams = ngram_analyzer.get_top(top_n_count)

    # ── 5. Анализ слов ────────────────────────────────────────────────────
    step = 4 if len(texts) == 1 else 5
    print(f'\n[{step}] Анализ слов ...')
    word_stats = WordStats()
    for text in texts.values():
        word_stats.process_text(text)
    top_words = word_stats.get_top(top_n_count)

    # ── Морфология и база ─────────────────────────────────────────────────
    print(f'\n[{step + 1}] Морфологический анализ и сохранение в базу ...')
    pos_dist: Counter = Counter()
    for filename, text in texts.items():
        result = analyze(text, top_n=top_n_count)
        pos_dist.update(result.pos_distribution)
        storage.save_document(
            filename,
            {'created_at': datetime.now().isoformat(timespec='seconds'),
             'total_words': result.total_words, 'unique_words': result.unique_words,
             'total_chars': result.total_chars, 'total_sentences': result.total_sentences},
            result.tokens, result.bigrams, result.trigrams, result.homonyms,
            db_path=args.db,
        )
        print(f'  - {filename}: неоднозначных слов разобрано: {len(result.homonyms):,}')

    # ── Вывод статистики ──────────────────────────────────────────────────
    _header('СТАТИСТИКА')

    print(f'\n  Общая информация:')
    print(f'    Всего символов     : {stats.total_chars:,}')
    print(f'    Уникальных символов: {stats.unique_chars}')
    print(f'    Всего слов         : {word_stats.total_words:,}')
    print(f'    Уникальных слов    : {word_stats.unique_words}')
    print(f'    Топ-{top_n_count} символов занимают : {summary["top_10_total_percent"]}%')
    print(f'    Остальных ({summary["others_count"]} шт.): {summary["others_total_percent"]}%')

    # Топ-N символов
    print(f'\n{"ТОП-" + str(top_n_count) + " СИМВОЛОВ":^70}')
    _separator('-')
    print(f'  {"№":<4} {"Символ":<10} {"Частота (%)":<15} {"Количество"}')
    _separator('-')
    for i, (char, freq) in enumerate(top_chars, 1):
        disp = Plotter._display_char(char)
        count = stats.stats[char]
        print(f'  {i:<4} {repr(disp):<10} {freq:<15.4f} {count}')

    # Топ-N слов
    if top_words:
        print(f'\n{"ТОП-" + str(top_n_count) + " СЛОВ":^70}')
        _separator('-')
        print(f'  {"№":<4} {"Слово":<20} {"Частота (%)":<15} {"Количество"}')
        _separator('-')
        for i, (word, freq) in enumerate(top_words, 1):
            count = word_stats.counter[word]
            print(f'  {i:<4} {word:<20} {freq:<15.4f} {count}')

    # Топ-N n-грамм
    if top_ngrams:
        label = 'БИГРАММЫ' if args.ngram == 2 else 'ТРИГРАММЫ'
        print(f'\n{"ТОП-" + str(top_n_count) + " " + label:^70}')
        _separator('-')
        print(f'  {"№":<4} {"N-грамма":<15} {"Частота (%)":<15} {"Количество"}')
        _separator('-')
        for i, (ng, freq) in enumerate(top_ngrams, 1):
            count = ngram_analyzer.counter[ng]
            print(f'  {i:<4} {repr(ng):<15} {freq:<15.4f} {count}')

    if pos_dist:
        print(f'\n{"ЧАСТИ РЕЧИ":^70}')
        _separator('-')
        for pos, count in pos_dist.most_common():
            print(f'  {Plotter.POS_NAMES.get(pos, pos):<20} {count:>10,}')

    # ── Визуализация ──────────────────────────────────────────────────────
    _header('ВИЗУАЛИЗАЦИЯ')
    print()

    path = Plotter.create_top_n_chart(top_chars)
    print(f'  Диаграмма топ-{top_n_count} символов  : {path.name}')

    if others:
        path = Plotter.create_others_chart(others)
        print(f'  Диаграмма остальных символов : {path.name}')

    path = Plotter.create_comparison_chart(top_chars, others)
    print(f'  Сравнительная (pie chart)    : {path.name}')

    if args.ngram == 2 and ngram_analyzer.total > 0:
        chars_list, matrix = ngram_analyzer.get_matrix(top_chars=20)
        path = Plotter.create_bigram_heatmap(chars_list, matrix)
        print(f'  Тепловая карта биграмм       : {path.name}')

    if len(texts) > 1 and per_file_top:
        path = Plotter.create_per_file_comparison(per_file_top)
        print(f'  Сравнение по файлам          : {path.name}')

    if top_words:
        path = Plotter.create_word_frequency_chart(top_words)
        print(f'  Частота слов                 : {path.name}')

    if pos_dist:
        path = Plotter.create_pos_chart(pos_dist)
        print(f'  Части речи                   : {path.name}')

    # ── Сохранение отчёта ─────────────────────────────────────────────────
    _header('СОХРАНЕНИЕ ОТЧЕТА')
    print()

    report = {
        'timestamp': datetime.now().isoformat(),
        'files_processed': list(texts.keys()),
        'settings': {
            'top_n': top_n_count,
            'ngram_size': args.ngram,
            'ignore_digits': args.no_digits,
            'ignore_punct': args.no_punct,
        },
        'char_stats': {
            'total_chars': stats.total_chars,
            'unique_chars': stats.unique_chars,
            'top_n_total_percent': summary['top_10_total_percent'],
            'others_count': summary['others_count'],
            'others_total_percent': summary['others_total_percent'],
        },
        'word_stats': {
            'total_words': word_stats.total_words,
            'unique_words': word_stats.unique_words,
        },
        'pos_distribution': dict(pos_dist),
        'top_chars': [
            {
                'rank': i + 1,
                'char': char,
                'display': Plotter._display_char(char),
                'frequency_percent': freq,
                'count': stats.stats[char],
            }
            for i, (char, freq) in enumerate(top_chars)
        ],
        'top_words': [
            {
                'rank': i + 1,
                'word': word,
                'frequency_percent': freq,
                'count': word_stats.counter[word],
            }
            for i, (word, freq) in enumerate(top_words)
        ],
        'top_ngrams': [
            {
                'rank': i + 1,
                'ngram': ng,
                'frequency_percent': freq,
                'count': ngram_analyzer.counter[ng],
            }
            for i, (ng, freq) in enumerate(top_ngrams)
        ],
    }

    report_path = REPORTS_DIR / 'analysis_report.json'
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'  Полный отчет (JSON) : {report_path.name}')

    csv_path = REPORTS_DIR / 'frequencies.csv'
    with open(csv_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Тип', 'Ранг', 'Элемент', 'Отображение', 'Частота (%)', 'Количество'])
        for item in report['top_chars']:
            writer.writerow(['символ', item['rank'], item['char'], item['display'],
                             item['frequency_percent'], item['count']])
        for item in report['top_words']:
            writer.writerow(['слово', item['rank'], item['word'], item['word'],
                             item['frequency_percent'], item['count']])
        for item in report['top_ngrams']:
            writer.writerow(['n-грамма', item['rank'], item['ngram'], item['ngram'],
                             item['frequency_percent'], item['count']])
    print(f'  CSV таблица         : {csv_path.name}')

    _separator()
    print('АНАЛИЗ ЗАВЕРШЕН УСПЕШНО!'.center(70))
    _separator()
    print()

    # ── Семантический анализ (интерактивный) ──────────────────────────────
    if args.semantic:
        semantic = SemanticAnalyzer(texts)
        semantic.interactive_loop()
    else:
        try:
            answer = input('  Хотите проанализировать значение слов? [y/N]: ').strip().lower()
            if answer in ('y', 'д', 'да', 'yes'):
                semantic = SemanticAnalyzer(texts)
                semantic.interactive_loop()
        except (EOFError, KeyboardInterrupt):
            pass


if __name__ == '__main__':
    main()