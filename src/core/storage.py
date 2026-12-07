"""Модуль работы с базой данных SQLite3.

Хранит документы, токены, последовательности (биграммы/триграммы)
и разрешённые значения омонимов.
"""

import json
import sqlite3
from pathlib import Path
from typing import Any

from .config import DB_DIR

_DEFAULT_DB = DB_DIR / "word_library.db"


def _normalize(text: str) -> str:
    return text.lower().replace("ё", "е")


def _get_connection(db_path: Path = _DEFAULT_DB) -> sqlite3.Connection:
    """Возвращает подключение к SQLite3 с включёнными внешними ключами.

    Args:
        db_path: Путь к файлу БД.

    Returns:
        Объект подключения sqlite3.Connection.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    # встроенный LOWER в SQLite не меняет регистр кириллицы
    conn.create_function("norm", 1, _normalize, deterministic=True)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: Path = _DEFAULT_DB) -> None:
    """Создаёт таблицы и индексы, если их ещё нет.

    Args:
        db_path: Путь к файлу БД.
    """
    conn = _get_connection(db_path)
    with conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                filename    TEXT    UNIQUE NOT NULL,
                created_at  TEXT    NOT NULL,
                total_words INTEGER NOT NULL DEFAULT 0,
                unique_words INTEGER NOT NULL DEFAULT 0,
                total_chars INTEGER NOT NULL DEFAULT 0,
                total_sentences INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS words (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id          INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                surface_form    TEXT NOT NULL,
                lemma           TEXT NOT NULL,
                pos             TEXT NOT NULL,
                grammar         TEXT NOT NULL DEFAULT '{}',
                is_stopword     INTEGER NOT NULL DEFAULT 0,
                is_punctuation  INTEGER NOT NULL DEFAULT 0,
                is_preposition  INTEGER NOT NULL DEFAULT 0,
                lang            TEXT NOT NULL DEFAULT 'ru',
                frequency       INTEGER NOT NULL DEFAULT 0,
                frequency_pct   REAL    NOT NULL DEFAULT 0.0,
                context_window  TEXT NOT NULL DEFAULT '[]',
                resolved_meaning TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS sequences (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id       INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                sequence_type TEXT NOT NULL,
                tokens        TEXT NOT NULL DEFAULT '[]',
                lemmas        TEXT NOT NULL DEFAULT '[]',
                frequency     INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS word_meanings (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id           INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                surface          TEXT NOT NULL,
                lemma            TEXT NOT NULL,
                resolved_pos     TEXT NOT NULL,
                resolved_meaning TEXT NOT NULL,
                context_window   TEXT NOT NULL DEFAULT '[]'
            );

            CREATE INDEX IF NOT EXISTS idx_words_lemma  ON words(lemma);
            CREATE INDEX IF NOT EXISTS idx_words_doc    ON words(doc_id);
            CREATE INDEX IF NOT EXISTS idx_words_pos    ON words(pos);
        """)
    conn.close()


def save_document(
    filename: str,
    stats: dict[str, Any],
    tokens: list[Any],
    bigrams: list[tuple],
    trigrams: list[tuple],
    homonyms: list[Any],
    db_path: Path = _DEFAULT_DB,
) -> int:
    """Сохраняет документ и все его токены в БД.

    При повторном запуске с тем же именем файла — удаляет старые данные
    и записывает заново (upsert через DELETE + INSERT).

    Args:
        filename: Имя файла (уникальный идентификатор документа).
        stats: Словарь с полями total_words, unique_words, total_chars,
               total_sentences, created_at.
        tokens: Список объектов Token из analyzer.py.
        bigrams: Список ((w1, w2), count).
        trigrams: Список ((w1, w2, w3), count).
        homonyms: Список токенов с разрешёнными значениями.
        db_path: Путь к файлу БД.

    Returns:
        id нового документа.
    """
    init_db(db_path)
    conn = _get_connection(db_path)

    with conn:
        # Upsert: удаляем старый документ (каскадное удаление дочерних записей)
        conn.execute("DELETE FROM documents WHERE filename = ?", (filename,))

        # Вставляем документ
        cur = conn.execute(
            """INSERT INTO documents
               (filename, created_at, total_words, unique_words,
                total_chars, total_sentences)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                filename,
                stats.get("created_at", ""),
                stats.get("total_words", 0),
                stats.get("unique_words", 0),
                stats.get("total_chars", 0),
                stats.get("total_sentences", 0),
            ),
        )
        doc_id = cur.lastrowid
        assert doc_id is not None  # после INSERT id есть всегда

        # Считаем частоту каждой леммы
        from collections import Counter
        lemma_counts: Counter = Counter(
            t.lemma for t in tokens
            if not t.is_punctuation and t.lang not in ("num", "punct")
        )
        total = sum(lemma_counts.values()) or 1

        # Вставляем токены
        word_rows = []
        for tok in tokens:
            freq = lemma_counts.get(tok.lemma, 0)
            freq_pct = round(freq / total * 100, 4) if not tok.is_punctuation else 0.0
            word_rows.append((
                doc_id,
                tok.surface,
                tok.lemma,
                tok.pos,
                json.dumps(tok.grammar, ensure_ascii=False),
                int(tok.is_stopword),
                int(tok.is_punctuation),
                int(tok.is_preposition),
                tok.lang,
                freq,
                freq_pct,
                json.dumps(tok.context_window, ensure_ascii=False),
                tok.resolved_meaning,
            ))

        conn.executemany(
            """INSERT INTO words
               (doc_id, surface_form, lemma, pos, grammar, is_stopword,
                is_punctuation, is_preposition, lang, frequency,
                frequency_pct, context_window, resolved_meaning)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            word_rows,
        )

        # Вставляем биграммы
        bigram_rows = [
            (doc_id, "bigram",
             json.dumps(list(seq), ensure_ascii=False),
             json.dumps(list(seq), ensure_ascii=False),
             cnt)
            for seq, cnt in bigrams
        ]
        conn.executemany(
            "INSERT INTO sequences (doc_id, sequence_type, tokens, lemmas, frequency) VALUES (?, ?, ?, ?, ?)",
            bigram_rows,
        )

        # Вставляем триграммы
        trigram_rows = [
            (doc_id, "trigram",
             json.dumps(list(seq), ensure_ascii=False),
             json.dumps(list(seq), ensure_ascii=False),
             cnt)
            for seq, cnt in trigrams
        ]
        conn.executemany(
            "INSERT INTO sequences (doc_id, sequence_type, tokens, lemmas, frequency) VALUES (?, ?, ?, ?, ?)",
            trigram_rows,
        )

        # Вставляем омонимы
        meaning_rows = [
            (doc_id, tok.surface, tok.lemma, tok.pos,
             tok.resolved_meaning,
             json.dumps(tok.context_window, ensure_ascii=False))
            for tok in homonyms
        ]
        if meaning_rows:
            conn.executemany(
                """INSERT INTO word_meanings
                   (doc_id, surface, lemma, resolved_pos, resolved_meaning, context_window)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                meaning_rows,
            )

    conn.close()
    return doc_id


def get_top_words(
    doc_id: int | None = None,
    n: int = 10,
    db_path: Path = _DEFAULT_DB,
) -> list[dict]:
    """Возвращает топ-N слов по частоте.

    Args:
        doc_id: ID документа. Если None — по всей базе.
        n: Количество слов.
        db_path: Путь к файлу БД.

    Returns:
        Список словарей с ключами lemma, pos, frequency, frequency_pct.
    """
    init_db(db_path)
    conn = _get_connection(db_path)

    where = "is_punctuation = 0 AND lang NOT IN ('num', 'punct')"
    params: tuple = ()
    if doc_id is not None:
        where += " AND doc_id = ?"
        params = (doc_id,)
    # проценты считаются от всех слов выборки, включая стоп-слова
    total = conn.execute(f"SELECT COUNT(*) FROM words WHERE {where}", params).fetchone()[0]
    rows = conn.execute(
        f"""SELECT lemma, pos, COUNT(*) as freq,
                   ROUND(COUNT(*) * 100.0 / ?, 4) as pct
            FROM words
            WHERE {where} AND is_stopword = 0
            GROUP BY lemma
            ORDER BY freq DESC
            LIMIT ?""",
        (total, *params, n),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_word_contexts(word: str, db_path: Path = _DEFAULT_DB) -> list[dict]:
    """Возвращает все вхождения слова с контекстным окном.

    Args:
        word: Поверхностная форма слова.
        db_path: Путь к файлу БД.

    Returns:
        Список словарей с ключами surface_form, lemma, pos,
        context_window, resolved_meaning, filename.
    """
    init_db(db_path)
    conn = _get_connection(db_path)
    rows = conn.execute(
        """SELECT w.surface_form, w.lemma, w.pos, w.context_window,
                  w.resolved_meaning, d.filename
           FROM words w
           JOIN documents d ON d.id = w.doc_id
           WHERE norm(w.surface_form) = norm(?)""",
        (word,),
    ).fetchall()
    conn.close()
    result = []
    for r in rows:
        item = dict(r)
        item["context_window"] = json.loads(item["context_window"])
        result.append(item)
    return result


def search_by_lemma(lemma: str, db_path: Path = _DEFAULT_DB) -> list[dict]:
    """Ищет токены по лемме или её части.

    Args:
        lemma: Лемма или её часть для поиска.
        db_path: Путь к файлу БД.

    Returns:
        Список словарей с данными о токенах.
    """
    init_db(db_path)
    conn = _get_connection(db_path)
    rows = conn.execute(
        """SELECT w.surface_form, w.lemma, w.pos, w.frequency,
                  w.frequency_pct, w.resolved_meaning, d.filename
           FROM words w
           JOIN documents d ON d.id = w.doc_id
           WHERE instr(norm(w.lemma), ?) > 0
           ORDER BY w.frequency DESC""",
        (_normalize(lemma),),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_all_documents(db_path: Path = _DEFAULT_DB) -> list[dict]:
    """Возвращает список всех документов в базе.

    Args:
        db_path: Путь к файлу БД.

    Returns:
        Список словарей с полями документов.
    """
    init_db(db_path)
    conn = _get_connection(db_path)
    rows = conn.execute(
        "SELECT * FROM documents ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_pos_distribution(
    doc_id: int | None = None,
    db_path: Path = _DEFAULT_DB,
) -> dict[str, int]:
    """Возвращает распределение частей речи.

    Args:
        doc_id: ID документа. Если None — по всей базе.
        db_path: Путь к файлу БД.

    Returns:
        Словарь {pos: count}.
    """
    init_db(db_path)
    conn = _get_connection(db_path)

    if doc_id is not None:
        rows = conn.execute(
            """SELECT pos, COUNT(*) as cnt FROM words
               WHERE doc_id = ? AND is_punctuation = 0
               GROUP BY pos ORDER BY cnt DESC""",
            (doc_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT pos, COUNT(*) as cnt FROM words
               WHERE is_punctuation = 0
               GROUP BY pos ORDER BY cnt DESC""",
        ).fetchall()

    conn.close()
    return {r["pos"]: r["cnt"] for r in rows}
