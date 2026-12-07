"""Чтение отзывов из CSV. На вход идут байты: так же читается и файл, и загрузка с веб-страницы."""

import codecs
import csv
import io

COLUMNS = ('text', 'review', 'content', 'body', 'отзыв', 'текст')


def _decode(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode('utf-16')
    if b'\x00' in data:
        raise ValueError('это не текстовый файл')
    try:
        return data.decode('utf-8-sig')
    except UnicodeDecodeError:
        return data.decode('cp1251', errors='replace')  # так сохраняет русский Excel


def read_reviews(data: bytes) -> list[str]:
    """Колонка из COLUMNS, а если таких нет, то первая. Первая строка — заголовок."""
    text = _decode(data)
    header = text.split('\n', 1)[0]
    # в файле из одной колонки запятая — часть отзыва, поэтому берём символ, которого в тексте нет
    delimiter = max(',;\t', key=header.count) if any(d in header for d in ',;\t') else '\x1f'
    reader = csv.DictReader(io.StringIO(text, newline=''), delimiter=delimiter)
    try:
        headers = reader.fieldnames
        if not headers:
            return []
        names = {h.strip().lower(): h for h in headers}
        column = next((names[c] for c in COLUMNS if c in names), headers[0])
        return [value.strip() for row in reader if (value := row[column]) and value.strip()]
    except csv.Error as e:
        raise ValueError(f'не получается разобрать CSV: {e}') from e
