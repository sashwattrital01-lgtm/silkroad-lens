FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY .streamlit ./.streamlit
COPY configs ./configs
COPY data/processed ./data/processed
COPY reports ./reports

EXPOSE 8501

CMD ["streamlit", "run", "src/silkroad_lens/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
