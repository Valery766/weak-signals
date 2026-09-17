# Образ API и воркера. Интерфейс собирается отдельным образом (web/).
FROM python:3.12-slim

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
COPY data/reports ./data/reports
COPY app.py .

VOLUME ["/data"]
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
