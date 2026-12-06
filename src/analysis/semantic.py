import os
import re
import json
import ssl
import urllib.request
import urllib.parse
from typing import Dict, List


class SemanticAnalyzer:
    """
    Семантический анализ выбранных слов. Все три режима — бесплатные.

      [1] pymorphy2     — морфология (часть речи, начальная форма) + конкорданс
                          Работает полностью офлайн
      [2] Word2Vec      — похожие по значению слова (gensim)
                          Обучается прямо на твоих текстах, офлайн
      [3] Wiktionary    — определение слова из Викисловаря
                          Бесплатно, без ключа, нужен интернет
    """

    _POS_NAMES = {
        'NOUN': 'существительное',   'VERB': 'глагол',
        'INFN': 'инфинитив',         'ADJF': 'прилагательное (полн.)',
        'ADJS': 'прилагательное (кратк.)',
        'ADVB': 'наречие',           'PRTF': 'причастие (полн.)',
        'PRTS': 'причастие (кратк.)','GRND': 'деепричастие',
        'NUMR': 'числительное',      'NPRO': 'местоимение',
        'PREP': 'предлог',           'CONJ': 'союз',
        'PRCL': 'частица',           'INTJ': 'междометие',
    }

    def __init__(self, texts: Dict[str, str]):
        self.texts = texts
        self._morph = None
        self._w2v = None

    # ── Инициализация модулей ─────────────────────────────────────────────

    def _load_pymorphy2(self) -> bool:
        if self._morph is not None:
            return True
        try:
            import pymorphy2
            self._morph = pymorphy2.MorphAnalyzer()
            return True
        except ImportError:
            print("  pymorphy2 не установлен: venv/bin/pip install pymorphy2")
            return False

    def _load_word2vec(self) -> bool:
        if self._w2v is not None:
            return True
        try:
            from gensim.models import Word2Vec
        except ImportError:
            print("  gensim не установлен: venv/bin/pip install gensim")
            return False

        print("  Обучение Word2Vec на загруженных текстах...")
        all_text = " ".join(self.texts.values()).lower()
        sentences = [
            re.findall(r'[а-яёa-z]+', sent)
            for sent in re.split(r'[.!?\n]+', all_text)
            if sent.strip()
        ]
        sentences = [s for s in sentences if s]

        if not sentences:
            print("  Недостаточно текста для обучения Word2Vec")
            return False

        self._w2v = Word2Vec(
            sentences,
            vector_size=100,
            window=5,
            min_count=1,
            epochs=100,
            workers=1,
        )
        total_words = sum(len(s) for s in sentences)
        print(f"  Модель обучена: {len(self._w2v.wv)} уникальных слов, {total_words} всего")
        if total_words < 500:
            print("  Совет: чем больше текстов в data/input/, тем точнее результаты")
        return True

    # ── Базовый анализ (конкорданс + счёт вхождений) ─────────────────────

    def _base_info(self, word: str) -> Dict:
        word_lower = word.lower().strip()
        pattern = re.compile(r'\b' + re.escape(word_lower) + r'\b', re.IGNORECASE)
        result: Dict = {
            'word': word_lower,
            'occurrences': {},
            'total_count': 0,
            'concordance': [],
        }

        for filename, text in self.texts.items():
            matches = pattern.findall(text)
            if matches:
                result['occurrences'][filename] = len(matches)
                result['total_count'] += len(matches)

        for filename, text in self.texts.items():
            for sent in re.split(r'(?<=[.!?\n])\s*', text):
                sent = sent.strip()
                if sent and pattern.search(sent):
                    result['concordance'].append(sent[:120])
                    if len(result['concordance']) >= 3:
                        break
            if len(result['concordance']) >= 3:
                break

        return result

    # ── Режим 1: pymorphy2 ────────────────────────────────────────────────

    def analyze_morphology(self, word: str) -> None:
        info = self._base_info(word)
        self._print_base(info)

        if not self._load_pymorphy2():
            return

        parsed = self._morph.parse(info['word'])[0]
        pos = str(parsed.tag.POS)
        print(f"\n  Морфология (pymorphy2):")
        print(f"    Начальная форма : {parsed.normal_form}")
        print(f"    Часть речи      : {self._POS_NAMES.get(pos, pos or '—')}")
        print(f"    Грамматика      : {parsed.tag}")
        print(f"    Уверенность     : {parsed.score:.0%}")

    # ── Режим 2: Word2Vec ─────────────────────────────────────────────────

    def analyze_word2vec(self, word: str) -> None:
        info = self._base_info(word)
        self._print_base(info)

        if not self._load_word2vec():
            return

        word_lower = info['word']
        if word_lower not in self._w2v.wv:
            print(f"\n  Word2Vec: слово '{word_lower}' не найдено в обученной модели")
            return

        similar = self._w2v.wv.most_similar(word_lower, topn=7)
        print(f"\n  Похожие слова (Word2Vec):")
        for sim_word, score in similar:
            bar = '█' * int(score * 20)
            print(f"    {sim_word:<20} {score:.3f}  {bar}")

    # ── Режим 3: Wiktionary API ───────────────────────────────────────────

    def analyze_wiktionary(self, word: str) -> None:
        """
        Ищет определение слова в Русском Викисловаре через MediaWiki API.
        При недоступности сети — использует pymorphy2 как запасной вариант.
        """
        info = self._base_info(word)
        self._print_base(info)

        word_lower = info['word']

        # Нормализуем слово через pymorphy2 для корректного поиска в Викисловаре
        search_word = word_lower
        if self._load_pymorphy2():
            normal = self._morph.parse(word_lower)[0].normal_form
            if normal != word_lower:
                search_word = normal

        encoded = urllib.parse.quote(search_word)
        url = (
            f"https://ru.wiktionary.org/w/api.php"
            f"?action=parse&page={encoded}&prop=wikitext&format=json"
        )

        print(f"\n  Викисловарь (wiktionary.org)...")
        if search_word != word_lower:
            print(f"  (ищем начальную форму: «{search_word}»)")
        try:
            try:
                import certifi
                ssl_ctx = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                ssl_ctx = ssl.create_default_context()
            req = urllib.request.Request(url, headers={'User-Agent': 'TextRecognitionProject/1.0'})
            with urllib.request.urlopen(req, timeout=7, context=ssl_ctx) as resp:
                data = json.loads(resp.read().decode('utf-8'))

            if 'error' in data:
                print(f"  Слово «{search_word}» не найдено в Викисловаре")
                self._wiktionary_fallback(word_lower)
                return

            wikitext = data.get('parse', {}).get('wikitext', {}).get('*', '')
            definitions = self._extract_definitions(wikitext)

            if definitions:
                print(f"  Значение:")
                for i, defn in enumerate(definitions[:5], 1):
                    print(f"    {i}. {defn}")
            else:
                print(f"  Определение в Викисловаре не найдено для слова «{word_lower}»")
                self._wiktionary_fallback(word_lower)

        except (urllib.error.URLError, OSError):
            print("  Нет подключения к интернету — использую pymorphy2 как запасной вариант")
            self._wiktionary_fallback(word_lower)
        except urllib.error.HTTPError as e:
            print(f"  Ошибка запроса: HTTP {e.code}")
            self._wiktionary_fallback(word_lower)
        except Exception as e:
            print(f"  Ошибка: {e}")
            self._wiktionary_fallback(word_lower)

    def _extract_definitions(self, wikitext: str) -> list:
        """Извлекает определения из раздела 'Значение' викитекста."""
        match = re.search(r'==== Значение ====\n(.*?)(?====|\Z)', wikitext, re.DOTALL)
        if not match:
            return []

        section = match.group(1)
        definitions = []
        for line in section.split('\n'):
            line = line.strip()
            if not line.startswith('#') or line.startswith('#:') or line.startswith('##'):
                continue
            # Убираем блоки {{пример|...}} и другие вложенные шаблоны целиком
            defn = line
            for _ in range(5):  # несколько проходов для вложенных скобок
                defn = re.sub(r'\{\{[^{}]*\}\}', '', defn)
            # Убираем ссылки [[текст|отображение]] -> отображение
            defn = re.sub(r'\[\[(?:[^\]|]+\|)?([^\]]+)\]\]', r'\1', defn)
            defn = re.sub(r"'{2,}", '', defn)
            defn = re.sub(r'^#+\s*', '', defn)
            defn = re.sub(r'\s+', ' ', defn).strip().rstrip(';,')
            if defn:
                definitions.append(defn)
        return definitions

    def _wiktionary_fallback(self, word: str) -> None:
        """Запасной вариант: морфологический анализ через pymorphy2."""
        if not self._load_pymorphy2():
            return
        parsed = self._morph.parse(word)[0]
        pos = str(parsed.tag.POS)
        print(f"\n  Морфология (pymorphy2, запасной вариант):")
        print(f"    Начальная форма : {parsed.normal_form}")
        print(f"    Часть речи      : {self._POS_NAMES.get(pos, pos or '—')}")
        print(f"    Грамматика      : {parsed.tag}")
        print(f"    Уверенность     : {parsed.score:.0%}")

    # ── Режим 4: все сразу ────────────────────────────────────────────────

    def analyze_all(self, word: str) -> None:
        print(f"\n  {'─' * 60}")
        print(f"  [1] МОРФОЛОГИЯ (pymorphy2)")
        self.analyze_morphology(word)

        print(f"\n  {'─' * 60}")
        print(f"  [2] ПОХОЖИЕ СЛОВА (Word2Vec)")
        self.analyze_word2vec(word)

        print(f"\n  {'─' * 60}")
        print(f"  [3] ОПРЕДЕЛЕНИЕ (Wiktionary)")
        self.analyze_wiktionary(word)

    # ── Вспомогательный вывод ─────────────────────────────────────────────

    def _print_base(self, info: Dict) -> None:
        word = info['word']
        total = info['total_count']
        print(f"\n  {'─' * 60}")
        print(f"  Слово: «{word}»")

        if total == 0:
            print(f"  В загруженных текстах не встречается")
        else:
            print(f"  Вхождений: {total}")
            for fname, cnt in info['occurrences'].items():
                print(f"    - {fname}: {cnt} раз(а)")

        if info['concordance']:
            print(f"\n  Примеры из текста:")
            pat = re.compile(re.escape(word), re.IGNORECASE)
            for i, sent in enumerate(info['concordance'], 1):
                highlighted = pat.sub(lambda m: f"[{m.group().upper()}]", sent)
                print(f"    {i}. {highlighted}")

    # ── Интерактивный режим ───────────────────────────────────────────────

    def interactive_loop(self) -> None:
        print(f"\n{'=' * 70}")
        print(f"{'СЕМАНТИЧЕСКИЙ АНАЛИЗ СЛОВ':^70}")
        print(f"{'=' * 70}")
        print(f"  Все режимы бесплатны:")
        print(f"    [1] pymorphy2   — морфология + конкорданс  (офлайн)")
        print(f"    [2] Word2Vec    — похожие слова             (офлайн)")
        print(f"    [3] Wiktionary  — определение из Викисловаря (нужен интернет)")
        print(f"    [4] Все три режима сразу")
        print(f"{'─' * 70}")

        mode_map = {
            '1': self.analyze_morphology,
            '2': self.analyze_word2vec,
            '3': self.analyze_wiktionary,
            '4': self.analyze_all,
        }
        mode_names = {
            '1': 'pymorphy2',
            '2': 'Word2Vec',
            '3': 'Wiktionary',
            '4': 'все три режима',
        }

        try:
            mode_input = input("  Режим [1/2/3/4]: ").strip()
        except (EOFError, KeyboardInterrupt):
            return

        if mode_input not in mode_map:
            print("  Неверный выбор, используется режим 1")
            mode_input = '1'

        print(f"  Выбран режим: {mode_names[mode_input]}")
        print(f"{'─' * 70}")

        analyze_fn = mode_map[mode_input]
        while True:
            try:
                word = input("\n  Введите слово (или Enter для выхода): ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not word:
                break
            analyze_fn(word)

        print()