"""История разборов в SQLite. Одна строка — один отзыв; повторный разбор файла заменяет старый."""

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .report import Report

SCHEMA = """CREATE TABLE IF NOT EXISTS reviews (
    source TEXT NOT NULL, created_at TEXT NOT NULL,
    text TEXT NOT NULL, label TEXT NOT NULL, score REAL NOT NULL)"""


def _connect(db: Path) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def save(db: Path, source: str, report: Report) -> None:
    now = datetime.now().isoformat(timespec='seconds')
    with closing(_connect(db)) as conn, conn:
        conn.execute('DELETE FROM reviews WHERE source = ?', (source,))
        conn.executemany('INSERT INTO reviews VALUES (?, ?, ?, ?, ?)',
                         [(source, now, r.text, r.label, r.score) for r in report.reviews])


def history(db: Path) -> list[dict]:
    with closing(_connect(db)) as conn:
        rows = conn.execute("""SELECT source, MAX(created_at) AS created_at, COUNT(*) AS total,
                                      SUM(label = 'negative') AS negative,
                                      SUM(label = 'neutral') AS neutral,
                                      SUM(label = 'positive') AS positive
                               FROM reviews GROUP BY source ORDER BY created_at DESC""")
        return [dict(r) for r in rows]
