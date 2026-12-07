FROM python:3.13-slim

ENV NLTK_DATA=/usr/local/share/nltk_data HF_HOME=/usr/local/share/huggingface PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

# сборка torch только для процессора: версия по умолчанию тянет гигабайты библиотек для видеокарт
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY review_analyzer ./review_analyzer
COPY data/sample_reviews.csv data/
# словари nltk и модель скачиваются при сборке, чтобы запуск не зависел от интернета
RUN mkdir -p "$NLTK_DATA" \
    && python -c "import review_analyzer.morphology; from review_analyzer.sentiment import classify; classify(['тест'])" \
    && python -c "import nltk; from nltk.corpus import wordnet; assert wordnet.synsets('cat')" \
    && chown -R 1000:1000 data
ENV HF_HUB_OFFLINE=1

USER 1000
EXPOSE 8000
ENTRYPOINT ["python", "-m", "review_analyzer"]
