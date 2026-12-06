"""Модуль морфологического и контекстного анализа текста.

Поддерживает русский язык через pymorphy3 и английский через nltk.
Язык каждого токена определяется автоматически по символам.
"""

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

# Попытка импорта pymorphy3
try:
    import pymorphy3
    _MORPH_RU = pymorphy3.MorphAnalyzer()
    _PYMORPHY3_AVAILABLE = True
    # слова в тексте повторяются: разбор каждого делаем один раз
    _parse_ru = lru_cache(maxsize=100_000)(_MORPH_RU.parse)
except ImportError:
    _MORPH_RU = None
    _PYMORPHY3_AVAILABLE = False

# Попытка импорта nltk
try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    from nltk.corpus import stopwords as nltk_stopwords

    def _ensure_nltk_data() -> None:
        """Скачивает только отсутствующие словари (они бывают и в zip)."""
        for path in ("taggers/averaged_perceptron_tagger_eng",
                     "corpora/wordnet", "corpora/stopwords"):
            for candidate in (path, path + ".zip"):
                try:
                    nltk.data.find(candidate)
                    break
                except LookupError:
                    pass
            else:
                try:
                    nltk.download(path.split("/")[1], quiet=True)
                except Exception:
                    pass

    _ensure_nltk_data()

    _LEMMATIZER_EN = WordNetLemmatizer()
    try:
        _STOPWORDS_EN = set(nltk_stopwords.words("english"))
    except Exception:
        _STOPWORDS_EN = set()
    _NLTK_AVAILABLE = True
except ImportError:
    _LEMMATIZER_EN = None
    _STOPWORDS_EN = set()
    _NLTK_AVAILABLE = False

# Стоп-слова русского языка (базовый список)
_STOPWORDS_RU = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как",
    "а", "то", "все", "она", "так", "его", "но", "да", "ты", "к", "у",
    "же", "вы", "за", "бы", "по", "только", "ее", "мне", "было", "вот",
    "от", "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда",
    "даже", "ну", "вдруг", "ли", "если", "уже", "или", "ни", "быть",
    "был", "него", "до", "вас", "нибудь", "опять", "уж", "вам", "ведь",
    "там", "потом", "себя", "ничего", "ей", "может", "они", "тут", "где",
    "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем", "была",
    "сам", "чтоб", "без", "будто", "чего", "раз", "тоже", "себе",
    "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
    "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти",
    "мой", "тем", "чтобы", "нее", "сейчас", "были", "куда", "зачем",
    "всех", "никогда", "можно", "при", "наконец", "два", "об", "другой",
    "хоть", "после", "над", "больше", "тот", "через", "эти", "нас",
    "про", "всего", "них", "какая", "много", "разве", "три", "эту",
    "моя", "впрочем", "хорошо", "свою", "этой", "перед", "иногда",
    "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда",
    "конечно", "всю", "между",
}

# Отображение тегов pymorphy3 → унифицированные POS
_PYMORPHY_POS_MAP = {
    "NOUN": "NOUN", "ADJF": "ADJ", "ADJS": "ADJ", "COMP": "ADJ",
    "VERB": "VERB", "INFN": "VERB", "PRTF": "ADJ", "PRTS": "ADJ",
    "GRND": "VERB", "NUMR": "NUM", "ADVB": "ADV", "NPRO": "PRON",
    "PRED": "ADV", "PREP": "PREP", "CONJ": "CONJ", "PRCL": "PART",
    "INTJ": "PART",
}

# Отображение тегов NLTK (Penn Treebank) → унифицированные POS
_NLTK_POS_MAP = {
    "NN": "NOUN", "NNS": "NOUN", "NNP": "NOUN", "NNPS": "NOUN",
    "VB": "VERB", "VBD": "VERB", "VBG": "VERB", "VBN": "VERB",
    "VBP": "VERB", "VBZ": "VERB",
    "JJ": "ADJ", "JJR": "ADJ", "JJS": "ADJ",
    "RB": "ADV", "RBR": "ADV", "RBS": "ADV",
    "IN": "PREP", "CC": "CONJ", "PRP": "PRON", "PRP$": "PRON",
    "WP": "PRON", "WP$": "PRON",
    "CD": "NUM", "DT": "PART", "MD": "VERB", "RP": "PART",
    "UH": "PART", "TO": "PREP", "WRB": "ADV", "WDT": "PRON",
    "EX": "PART", "FW": "NOUN", "LS": "NUM", "PDT": "PART",
    "POS": "PART", "SYM": "PUNCT",
}


@dataclass
class Token:
    """Структура одного токена после анализа."""
    surface: str                        # Оригинальная форма
    lemma: str                          # Лемма / нормальная форма
    pos: str                            # Часть речи
    grammar: dict                       # Грамматические признаки
    lang: str                           # 'ru' / 'en' / 'punct' / 'num'
    position: int                       # Индекс в списке токенов
    context_window: list[str] = field(default_factory=list)  # ±2 слова
    is_stopword: bool = False
    is_punctuation: bool = False
    is_preposition: bool = False
    resolved_meaning: str = ""          # Результат контекстного анализа


@dataclass
class AnalysisResult:
    """Результаты полного анализа текста."""
    tokens: list[Token]
    total_words: int
    unique_words: int
    total_chars: int
    total_sentences: int
    top_words: list[tuple[str, float]]      # (лемма, частота %)
    pos_distribution: dict[str, int]
    bigrams: list[tuple[tuple[str, str], int]]
    trigrams: list[tuple[tuple[str, str, str], int]]
    homonyms: list[Token]               # Токены с разрешёнными омонимами


# ─────────────────────────────────────────────────────────────────────────────
# Вспомогательные функции
# ─────────────────────────────────────────────────────────────────────────────

def _detect_lang(word: str) -> str:
    """Определяет язык слова по символам.

    Args:
        word: Слово для определения языка.

    Returns:
        'ru', 'en', 'num' или 'punct'.
    """
    if re.fullmatch(r"\d+([.,]\d+)?", word):
        return "num"
    if re.fullmatch(r"[^\w\s]+", word, flags=re.UNICODE):
        return "punct"
    ru_count = sum(1 for c in word if "\u0400" <= c <= "\u04ff")
    en_count = sum(1 for c in word if c.isascii() and c.isalpha())
    if ru_count >= en_count:
        return "ru"
    return "en"


def _tokenize(text: str) -> list[str]:
    """Разбивает текст на токены (слова, знаки препинания, цифры).

    Args:
        text: Исходный текст.

    Returns:
        Список строковых токенов.
    """
    # Разбиваем по пробелам, сохраняя знаки препинания
    pattern = r"\w+(?:['-]\w+)*|[^\w\s]"
    return re.findall(pattern, text, flags=re.UNICODE)


def _count_sentences(text: str) -> int:
    """Подсчитывает приблизительное количество предложений.

    Args:
        text: Исходный текст.

    Returns:
        Число предложений.
    """
    count = len(re.findall(r"[.!?]+", text))
    return max(count, 1)


def _morph_ru(word: str) -> dict[str, Any]:
    """Морфологический анализ русского слова через pymorphy3.

    Args:
        word: Слово для анализа.

    Returns:
        Словарь с ключами: lemma, pos, grammar, score, parses.
    """
    if not _PYMORPHY3_AVAILABLE:
        return {"lemma": word.lower(), "pos": "NOUN", "grammar": {}, "score": 1.0, "parses": []}

    parses = _parse_ru(word)
    best = parses[0]
    tag = best.tag

    pos_raw = tag.POS or "NOUN"
    pos = _PYMORPHY_POS_MAP.get(pos_raw, "NOUN")

    grammar = {}
    if tag.case:
        grammar["case"] = tag.case
    if tag.number:
        grammar["number"] = tag.number
    if tag.tense:
        grammar["tense"] = tag.tense
    if tag.gender:
        grammar["gender"] = tag.gender
    if tag.person:
        grammar["person"] = tag.person

    return {
        "lemma": best.normal_form,
        "pos": pos,
        "grammar": grammar,
        "score": best.score,
        "parses": parses,
    }


def _morph_en(word: str, nltk_pos: str = "n") -> dict[str, Any]:
    """Морфологический анализ английского слова через nltk.

    Args:
        word: Слово для анализа.
        nltk_pos: Тег части речи из nltk (для лемматизации).

    Returns:
        Словарь с ключами: lemma, pos, grammar.
    """
    if not _NLTK_AVAILABLE:
        return {"lemma": word.lower(), "pos": "NOUN", "grammar": {}}

    # Маппинг для лемматизатора WordNet
    wn_map = {"VERB": "v", "ADJ": "a", "ADV": "r"}
    pos_unified = _NLTK_POS_MAP.get(nltk_pos, "NOUN")
    wn_pos = wn_map.get(pos_unified, "n")

    try:
        lemma = _LEMMATIZER_EN.lemmatize(word.lower(), pos=wn_pos)
    except LookupError:  # словарь не скачался
        lemma = word.lower()
    return {"lemma": lemma, "pos": pos_unified, "grammar": {}}


def _resolve_homonym(word: str, parses: list, left: list[str],
                     right: list[str]) -> tuple[str, str, str]:
    """Разрешает омоним через контекстные эвристики.

    Эвристика 1: предлог перед словом → NOUN.
    Эвристика 2: существительное/местоимение справа → VERB.
    Эвристика 3: вариант с наибольшим score.

    Args:
        word: Анализируемое слово.
        parses: Список разборов от pymorphy3.
        left: До двух слов перед анализируемым.
        right: До двух слов после него.

    Returns:
        Кортеж (лемма, pos, resolved_meaning).
    """
    if not parses:
        return word.lower(), "NOUN", ""

    # Собираем уникальные варианты разбора
    variants = []
    seen = set()
    for p in parses:
        pos_raw = p.tag.POS or "NOUN"
        pos = _PYMORPHY_POS_MAP.get(pos_raw, "NOUN")
        key = (p.normal_form, pos)
        if key not in seen:
            seen.add(key)
            variants.append((p.normal_form, pos, p.score))

    if len(variants) <= 1:
        lemma, pos, _ = variants[0]
        return lemma, pos, ""

    # Слова перед и после в контексте (в нижнем регистре)
    before = [w.lower() for w in left]
    after = [w.lower() for w in right]

    prepositions = {"из", "от", "для", "без", "со", "до", "по", "при",
                    "через", "над", "под", "за", "об", "на", "в", "с"}

    # Эвристика 1: предлог прямо перед словом → существительное
    if before and before[-1] in prepositions:
        noun_variants = [(l, p, s) for l, p, s in variants if p == "NOUN"]
        if noun_variants:
            lemma, pos, _ = max(noun_variants, key=lambda x: x[2])
            meaning = f"существительное (лемма: {lemma})"
            return lemma, pos, meaning

    # Эвристика 2: анализируем следующий токен
    if after:
        next_word = after[0]
        if _PYMORPHY3_AVAILABLE:
            next_parses = _parse_ru(next_word)
            if next_parses:
                next_pos_raw = next_parses[0].tag.POS or ""
                next_pos = _PYMORPHY_POS_MAP.get(next_pos_raw, "")
                if next_pos in ("NOUN", "PRON"):
                    verb_variants = [(l, p, s) for l, p, s in variants if p == "VERB"]
                    if verb_variants:
                        lemma, pos, _ = max(verb_variants, key=lambda x: x[2])
                        meaning = f"глагол (лемма: {lemma})"
                        return lemma, pos, meaning

    # Эвристика 3: наибольший score
    lemma, pos, _ = max(variants, key=lambda x: x[2])
    pos_ru = {
        "NOUN": "существительное", "VERB": "глагол", "ADJ": "прилагательное",
        "ADV": "наречие", "PREP": "предлог", "CONJ": "союз",
        "PRON": "местоимение", "NUM": "числительное", "PART": "частица",
    }
    meaning = f"{pos_ru.get(pos, pos)} (лемма: {lemma})"
    return lemma, pos, meaning


# ─────────────────────────────────────────────────────────────────────────────
# Основная функция анализа
# ─────────────────────────────────────────────────────────────────────────────

def analyze(text: str, include_stopwords: bool = False, top_n: int = 10) -> AnalysisResult:
    """Выполняет полный морфологический и контекстный анализ текста.

    Args:
        text: Исходный текст.
        include_stopwords: Включать ли стоп-слова в топ слов и n-граммы.
        top_n: Число слов в топе.

    Returns:
        AnalysisResult с полными данными анализа.
    """
    raw_tokens = _tokenize(text)
    total_chars = len(text)
    total_sentences = _count_sentences(text)

    # NLTK POS-теги для английского
    en_pos_tags: dict[int, str] = {}
    if _NLTK_AVAILABLE:
        try:
            words_with_idx = [(i, t) for i, t in enumerate(raw_tokens)
                              if _detect_lang(t) == "en"]
            if words_with_idx:
                idxs, words_only = zip(*words_with_idx)
                tagged = nltk.pos_tag(list(words_only))
                for idx, (_, tag) in zip(idxs, tagged):
                    en_pos_tags[idx] = tag
        except Exception:
            pass

    # Первый проход: формируем список токенов без контекста
    tokens: list[Token] = []
    for i, surface in enumerate(raw_tokens):
        lang = _detect_lang(surface)

        if lang == "punct":
            tok = Token(
                surface=surface, lemma=surface, pos="PUNCT",
                grammar={}, lang="punct", position=i,
                is_punctuation=True,
            )
            tokens.append(tok)
            continue

        if lang == "num":
            tok = Token(
                surface=surface, lemma=surface, pos="NUM",
                grammar={}, lang="num", position=i,
            )
            tokens.append(tok)
            continue

        if lang == "ru":
            info = _morph_ru(surface)
            lemma = info["lemma"]
            pos = info["pos"]
            grammar = info["grammar"]
            score = info["score"]
            parses = info.get("parses", [])
        else:  # en
            nltk_tag = en_pos_tags.get(i, "NN")
            info = _morph_en(surface, nltk_pos=nltk_tag)
            lemma = info["lemma"]
            pos = info["pos"]
            grammar = info["grammar"]
            score = 1.0
            parses = []

        is_sw = (lemma.lower() in _STOPWORDS_RU) or (lemma.lower() in _STOPWORDS_EN)
        is_prep = (pos == "PREP")

        tok = Token(
            surface=surface, lemma=lemma, pos=pos,
            grammar=grammar, lang=lang, position=i,
            is_stopword=is_sw, is_punctuation=False, is_preposition=is_prep,
        )

        # Контекстный анализ омонимов (только русский с score < 1.0)
        if lang == "ru" and score < 1.0 and len(parses) > 1 and _PYMORPHY3_AVAILABLE:
            tok._parses = parses  # временно сохраняем для второго прохода
            tok._needs_context = True
        else:
            tok._parses = []
            tok._needs_context = False

        tokens.append(tok)

    # Второй проход: заполняем контекстные окна и разрешаем омонимы
    word_tokens = [t for t in tokens if not t.is_punctuation and t.lang not in ("num", "punct")]

    for word_idx, tok in enumerate(word_tokens):
        # Контекстное окно ±2 слова (только слова, не пунктуация)
        left = [w.surface for w in word_tokens[max(0, word_idx - 2):word_idx]]
        right = [w.surface for w in word_tokens[word_idx + 1:word_idx + 3]]
        tok.context_window = left + right

        # Разрешение омонимов
        if tok._needs_context:
            lemma, pos, meaning = _resolve_homonym(tok.surface, tok._parses, left, right)
            if meaning:
                tok.lemma = lemma
                tok.pos = pos
                tok.resolved_meaning = meaning

    # Убираем временные поля
    for tok in tokens:
        tok.__dict__.pop("_parses", None)
        tok.__dict__.pop("_needs_context", None)

    # Статистика слов
    word_lemmas = [
        t.lemma for t in tokens
        if not t.is_punctuation and t.lang not in ("num", "punct")
    ]
    total_words = len(word_lemmas)

    filtered_lemmas = [
        l for l, t in zip(word_lemmas, [
            tk for tk in tokens if not tk.is_punctuation and tk.lang not in ("num", "punct")
        ])
        if include_stopwords or not t.is_stopword
    ]

    lemma_counts = Counter(filtered_lemmas)
    unique_words = len(Counter(word_lemmas))

    top_total = sum(lemma_counts.values()) or 1
    top_words = [
        (lemma, round(count / top_total * 100, 4))
        for lemma, count in lemma_counts.most_common(top_n)
    ]

    # Распределение частей речи
    pos_dist: dict[str, int] = Counter(
        t.pos for t in tokens
        if not t.is_punctuation and t.lang not in ("num", "punct")
    )

    # N-граммы по леммам (без стоп-слов, если не задано иное)
    ngram_lemmas = [
        t.lemma for t in tokens
        if not t.is_punctuation and t.lang not in ("num", "punct")
        and (include_stopwords or not t.is_stopword)
    ]

    bigrams_raw = Counter(
        (ngram_lemmas[i], ngram_lemmas[i + 1])
        for i in range(len(ngram_lemmas) - 1)
    )
    trigrams_raw = Counter(
        (ngram_lemmas[i], ngram_lemmas[i + 1], ngram_lemmas[i + 2])
        for i in range(len(ngram_lemmas) - 2)
    )

    bigrams = bigrams_raw.most_common(20)
    trigrams = trigrams_raw.most_common(20)

    # Омонимы с разрешёнными значениями
    homonyms = [t for t in tokens if t.resolved_meaning]

    return AnalysisResult(
        tokens=tokens,
        total_words=total_words,
        unique_words=unique_words,
        total_chars=total_chars,
        total_sentences=total_sentences,
        top_words=top_words,
        pos_distribution=dict(pos_dist),
        bigrams=bigrams,
        trigrams=trigrams,
        homonyms=homonyms,
    )