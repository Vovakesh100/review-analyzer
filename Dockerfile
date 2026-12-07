FROM python:3.13-slim

ENV NLTK_DATA=/usr/local/share/nltk_data MPLCONFIGDIR=/tmp/matplotlib PYTHONDONTWRITEBYTECODE=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data/input/kolobok.txt data/input/
# импорт модуля скачивает словари nltk: так они попадают в образ, а не качаются при каждом запуске
# без заранее созданной папки nltk не находит, куда сохранять; вторая команда падает, если словарей нет
RUN mkdir -p "$NLTK_DATA" \
    && python -c "import src.analysis.morphology" \
    && python -c "import nltk; assert nltk.pos_tag(['cats']); from nltk.corpus import wordnet; assert wordnet.synsets('cat')" \
    && chown -R 1000:1000 data

USER 1000
ENTRYPOINT ["python", "-m", "src.main"]
