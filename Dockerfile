# Образ API и воркера. Интерфейс собирается отдельным образом (web/).
# Тег базового образа закреплён до патча: с плавающим `python:3.12-slim` образ,
# собранный жюри через две недели, отличается от проверенного нами, а `pip
# install` подтянет к нему другие колёса. Воспроизводимость сборки — часть
# критерия «успешность развёртывания по инструкции».
FROM python:3.12.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WS_DATA_DIR=/data

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY static ./static
COPY docs ./docs
COPY data/dataset ./data/dataset
COPY data/model ./data/model
# Признаки обучающей выборки едут в образ вместе с моделью: на них держится
# обещание «проверка 100 названий организаторов идёт без ключей и без сети»
# (scripts/predict_stage1.py берёт готовый вектор по id из словаря терминов).
# Без этого каталога проверка внутри контейнера молча уходит в источники
# и требует оплаченного ключа OpenAlex. Комплектность стережёт tools/ci/smoke_test.py.
COPY data/features ./data/features
COPY data/reports ./data/reports
COPY app.py .

VOLUME ["/data"]
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
