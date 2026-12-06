import json
from pathlib import Path
from typing import List, Dict

from .config import INPUT_DIR


class FileHandler:
    """Обработчик входных файлов"""

    SUPPORTED_EXTENSIONS = {'.txt', '.json', '.csv'}
    # Порядок попытки кодировок: utf-8, cp1251 (Windows), latin-1 (крайний случай)
    ENCODINGS = ('utf-8', 'utf-8-sig', 'cp1251', 'latin-1')

    @classmethod
    def get_files(cls) -> List[Path]:
        files = []
        for ext in cls.SUPPORTED_EXTENSIONS:
            files.extend(INPUT_DIR.glob(f"*{ext}"))
        return sorted(files)

    @classmethod
    def read_file(cls, file_path: Path) -> str:
        """Прочитать файл, перебирая кодировки пока не найдёт подходящую"""
        for encoding in cls.ENCODINGS:
            try:
                if file_path.suffix == '.json':
                    with open(file_path, 'r', encoding=encoding) as f:
                        data = json.load(f)
                    return cls._extract_text_from_json(data)
                else:
                    with open(file_path, 'r', encoding=encoding) as f:
                        return f.read()
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            except Exception as e:
                print(f"  Ошибка чтения {file_path.name}: {e}")
                return ""

        print(f"  Не удалось определить кодировку: {file_path.name}")
        return ""

    @classmethod
    def _extract_text_from_json(cls, data) -> str:
        """Извлечь все текстовые строки из JSON-структуры"""
        if isinstance(data, dict):
            parts = []
            for value in data.values():
                if isinstance(value, str):
                    parts.append(value)
                elif isinstance(value, (dict, list)):
                    parts.append(cls._extract_text_from_json(value))
            return " ".join(parts)
        elif isinstance(data, list):
            return " ".join(cls._extract_text_from_json(item) for item in data)
        return str(data)

    @classmethod
    def load_all_texts(cls) -> Dict[str, str]:
        """Загрузить все тексты из папки input"""
        texts = {}
        for file_path in cls.get_files():
            content = cls.read_file(file_path)
            if content:
                texts[file_path.name] = content
        return texts