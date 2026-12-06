import os
from pathlib import Path

# Базовая директория проекта
BASE_DIR = Path(__file__).parent.parent.parent

# Пути к данным
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
CHARTS_DIR = OUTPUT_DIR / "charts"
REPORTS_DIR = OUTPUT_DIR / "reports"
STORAGE_DIR = DATA_DIR / "storage"
DB_DIR = STORAGE_DIR / "db"

# Параметры анализа
N_GRAM_SIZE = 1
MIN_FREQUENCY = 0.01
TOP_N = 10

# Фильтрация символов
# Пробелы (\n, \t, пробел) всегда учитываются
IGNORE_DIGITS = False       # True — не считать цифры
IGNORE_PUNCTUATION = False  # True — не считать знаки препинания

# Создаем папки при импорте
for directory in [INPUT_DIR, OUTPUT_DIR, CHARTS_DIR, REPORTS_DIR, DB_DIR]:
    directory.mkdir(parents=True, exist_ok=True)