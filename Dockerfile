FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml Makefile ./
COPY src/ ./src/
COPY tests/ ./tests/

RUN python -m unittest discover -s tests -p "test_*.py" -v

EXPOSE 8080

CMD ["sh", "-c", "python -m unittest discover -s tests -p 'test_*.py' -v && python -m voice_audit.cli benchmark --calls 100000 --workers 4 --output reports/audit-summary.json"]
