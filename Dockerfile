FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CONSULTAI_HOME=/app \
    CONSULTAI_PROVIDER=demo

WORKDIR /app

# Dependencies first, so this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps .

COPY data ./data
COPY eval ./eval
COPY ui ./ui
COPY .streamlit ./.streamlit

# Run as an unprivileged user. The drafts folder is created here, owned by that user,
# so a mounted volume inherits the right owner.
RUN useradd --create-home --uid 10001 appuser && mkdir /app/drafts && chown -R appuser /app
USER appuser

# Build the search index and download the embedding model at build time,
# so the first request does not need internet access.
RUN python -m consultai.search

EXPOSE 8000 8501
CMD ["uvicorn", "consultai.api:app", "--host", "0.0.0.0", "--port", "8000"]
