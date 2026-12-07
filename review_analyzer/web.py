"""Веб-страница: загрузить CSV и получить отчёт. Присланные отзывы нигде не сохраняются."""

import os
from html import escape

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse

from . import llm
from .report import STYLE, build_report, to_html
from .reviews import read_reviews
from .sentiment import classify

# shortcut: размер проверяется после приёма файла; перед открытым сервером поставить ограничение в прокси
MAX_BYTES, MAX_REVIEWS = 1_000_000, 500

app = FastAPI(title='Review Analyzer')
llm.load_env()


def _summary_enabled() -> bool:
    # по умолчанию выключено: иначе посторонние тратили бы лимит вашего ключа
    return os.environ.get('ENABLE_WEB_SUMMARY') == '1'


def _page(body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(f'<!doctype html><html lang="ru"><meta charset="utf-8">'
                        f'<meta name="viewport" content="width=device-width,initial-scale=1">'
                        f'<title>Анализ отзывов</title><style>{STYLE}</style>{body}</html>', status)


def _error(message: str, status: int = 400) -> HTMLResponse:
    return _page(f'<h1>Не получилось</h1><p>{escape(message)}</p><p><a href="/">Назад</a></p>', status)


@app.get('/', response_class=HTMLResponse)
def form() -> HTMLResponse:
    summary = ('<p><label><input type="checkbox" name="summary"> Пересказать жалобы нейросетью '
               '(отрицательные отзывы уйдут внешнему сервису)</label></p>') if _summary_enabled() else ''
    return _page(
        '<h1>Анализ отзывов</h1>'
        f'<p>CSV с заголовком и колонкой <code>text</code>, не больше {MAX_REVIEWS} отзывов и 1 МБ.</p>'
        '<form method="post" action="/analyze" enctype="multipart/form-data">'
        '<p><label>Файл с отзывами <input type="file" name="file" accept=".csv,.txt" required></label></p>'
        f'{summary}<p><button>Разобрать</button></p></form>')


# обычная функция, не async: FastAPI запустит её в отдельном потоке, и модель не остановит сервер
@app.post('/analyze', response_class=HTMLResponse)
def analyze_file(file: UploadFile = File(...), summary: str = Form('')) -> HTMLResponse:
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return _error('Файл слишком большой: нужно не больше 1 МБ', 413)
    try:
        texts = read_reviews(data)
    except ValueError as e:
        return _error(f'Ошибка: {e}')
    if not texts:
        return _error('В файле нет отзывов')
    if len(texts) > MAX_REVIEWS:
        return _error(f'Слишком много отзывов: нужно не больше {MAX_REVIEWS}')

    report = build_report(texts, classify)
    retelling = ''
    negative = [r.text for r in report.reviews if r.label == 'negative']
    if summary and negative and _summary_enabled():
        try:
            retelling = llm.summarize(negative)[1]
        except llm.LLMError:
            retelling = 'Пересказ не получен: нейросеть не ответила.'
    return HTMLResponse(to_html(report, file.filename or 'файл', retelling))
