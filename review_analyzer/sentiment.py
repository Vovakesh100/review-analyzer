"""Тональность отзыва: небольшая русская модель, считает на обычном процессоре."""

import os
from functools import lru_cache

MODEL = 'seara/rubert-tiny2-russian-sentiment'  # лицензия MIT
REVISION = 'ad9be38671d4444945734cce7cdaadacc5002cc4'  # закреплена: модель не изменится без нас
BATCH = 32


@lru_cache(maxsize=1)
def _load():
    # импорт здесь: torch грузится несколько секунд и не нужен тестам и --history
    os.environ.setdefault('HF_HUB_VERBOSITY', 'error')
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from transformers.utils import logging

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, use_safetensors=True)
    return tokenizer, model.eval()


def classify(texts: list[str]) -> list[tuple[str, float]]:
    """Для каждого текста возвращает (метка, уверенность): negative, neutral или positive."""
    import torch

    tokenizer, model = _load()
    result: list[tuple[str, float]] = []
    for start in range(0, len(texts), BATCH):
        inputs = tokenizer(texts[start:start + BATCH], padding=True, truncation=True,
                           max_length=512, return_tensors='pt')
        with torch.no_grad():
            scores = model(**inputs).logits.softmax(dim=-1)
        for score, index in zip(*(t.tolist() for t in scores.max(dim=-1)), strict=True):
            result.append((model.config.id2label[index], score))
    return result
