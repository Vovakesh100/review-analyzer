import os

import pytest

from review_analyzer.sentiment import classify


@pytest.mark.skipif(not os.environ.get("RUN_MODEL_TESTS"), reason="качает модель из интернета")
def test_real_model():
    labels = [label for label, _ in classify(["Отличный магазин, всё понравилось!",
                                              "Ужасный сервис, деньги не вернули."])]
    assert labels == ["positive", "negative"]
