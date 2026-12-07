# Russian Text Analyzer

[![CI](https://github.com/Vovakesh100/russian-text-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/Vovakesh100/russian-text-analyzer/actions/workflows/ci.yml)

[Русская версия](#анализатор-русского-текста)

A Python command-line tool that collects text statistics, tags Russian words with parts of speech
using neighbouring words, stores the results in SQLite and draws charts.
Coursework project (RUDN University, Faculty of Artificial Intelligence).

The program's console output and chart labels are in Russian.

## Features
- frequencies of characters, words, bigrams and trigrams;
- morphology (`pymorphy3` for Russian, `nltk` for English) with context-based disambiguation;
- `matplotlib` charts, JSON and CSV reports;
- a SQLite database you can query;
- interactive mode: base form of a word, similar words (Word2Vec), definition from Wiktionary.

## Installation
Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On the first run `nltk` downloads its English data.

## Run with Docker

```bash
docker compose run --rm analyzer
```

Files are read from `data/input/`; results appear in `data/output/`. Flags go after `analyzer`.

## Usage
Put `.txt`, `.json` or `.csv` files into `data/input/` (a sample, `kolobok.txt`, is already there) and run:

```bash
.venv/bin/python -m src.main
```

For CSV files the `text`, `content` or `body` column is read, otherwise the first one. The first row is a header.
Charts and reports go to `data/output/`, the database to `data/storage/db/`.

| Flag | Description |
|---|---|
| `--top N` | number of items in the top lists (default 10) |
| `--ngram 2\|3` | bigrams or trigrams |
| `--no-digits`, `--no-punct` | do not count digits or punctuation |
| `--semantic` | open the interactive word explorer right away |
| `--stats` | statistics for the whole database |
| `--list-docs` | list of analysed files |
| `--search-lemma кот` | find words by their base form |
| `--show-contexts коты` | neighbouring words for each occurrence |
| `--db PATH` | use another database file |

`--stats`, `--list-docs`, `--search-lemma` and `--show-contexts` only query the database; no analysis is run.

## Example
`.venv/bin/python -m src.main --stats` after analysing the folk tale "Kolobok" (excerpt):

```
Документов: 1, слов: 404
  колобок                    19  4.703%
  уйти                       18  4.4554%
  волк                        6  1.4851%
```

That is 1 document and 404 words; each row shows a word, its count and its share.

![Parts of speech in "Kolobok"](docs/images/pos_distribution.png)

## Checks

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check .
.venv/bin/mypy
.venv/bin/python -m pytest -q
```

## Limitations
- Context disambiguation uses simple rules, not a trained model, so it makes mistakes in ambiguous cases.
- The whole text is kept in memory: 3.7 million characters need about 1 GB.

---

## Анализатор русского текста

Консольная программа на Python: считает статистику текста, разбирает слова по частям речи
с учётом соседних слов, сохраняет результат в SQLite и строит графики.
Учебный проект (РУДН, факультет искусственного интеллекта).

### Что умеет
- частоты символов, слов, биграмм и триграмм;
- морфология (`pymorphy3` для русского, `nltk` для английского) и разбор неоднозначных слов по контексту;
- графики `matplotlib`, отчёты JSON и CSV;
- база SQLite и запросы к ней;
- интерактивный режим: начальная форма слова, похожие слова (Word2Vec), определение из Викисловаря.

### Установка
Нужен Python 3.10 или новее.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

При первом запуске `nltk` скачает английские словари.

### Запуск в Docker

```bash
docker compose run --rm analyzer
```

Файлы берутся из `data/input/`, результаты появляются в `data/output/`. Флаги пишутся после `analyzer`.

### Запуск
Положите файлы `.txt`, `.json` или `.csv` в `data/input/` (там уже лежит пример `kolobok.txt`) и выполните:

```bash
.venv/bin/python -m src.main
```

В CSV берётся колонка `text`, `content` или `body`, а если таких нет, то первая. Первая строка считается заголовком.
Графики и отчёты появляются в `data/output/`, база — в `data/storage/db/`.

| Флаг | Что делает |
|---|---|
| `--top N` | сколько элементов показывать в топах (по умолчанию 10) |
| `--ngram 2\|3` | биграммы или триграммы |
| `--no-digits`, `--no-punct` | не считать цифры или знаки препинания |
| `--semantic` | сразу открыть интерактивный разбор слов |
| `--stats` | статистика по всей базе |
| `--list-docs` | список разобранных файлов |
| `--search-lemma кот` | найти слова по начальной форме |
| `--show-contexts коты` | соседние слова для каждого вхождения |
| `--db PATH` | другой файл базы |

Последние четыре запроса только читают базу, анализ не запускается.

### Пример
`.venv/bin/python -m src.main --stats` после разбора «Колобка» (фрагмент):

```
Документов: 1, слов: 404
  колобок                    19  4.703%
  уйти                       18  4.4554%
  волк                        6  1.4851%
```

![Части речи в «Колобке»](docs/images/pos_distribution.png)

### Проверки

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check .
.venv/bin/mypy
.venv/bin/python -m pytest -q
```

### Ограничения
- Разбор по контексту — простые правила, а не обученная модель; в неоднозначных случаях он ошибается.
- Весь текст держится в памяти: на 3,7 млн символов нужно около 1 ГБ.
