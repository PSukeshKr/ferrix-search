# syntax=docker/dockerfile:1.7

FROM rust:1.100.0-slim-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY Cargo.toml pyproject.toml README.md LICENSE ./
COPY crates ./crates
COPY python ./python

RUN python3 -m pip install --no-cache-dir --break-system-packages "maturin==1.7.4" \
    && maturin build --release --out /dist --interpreter python3

FROM python:3.12.7-slim-bookworm AS runtime

RUN groupadd --system ferrix && useradd --system --gid ferrix --create-home ferrix

WORKDIR /app
COPY --from=builder /dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm -rf /tmp/*.whl

RUN mkdir -p /app/data/index && chown -R ferrix:ferrix /app

USER ferrix

ENV FERRIX_INDEX_DIR=/app/data/index \
    FERRIX_HOST=0.0.0.0 \
    FERRIX_PORT=8080 \
    PYTHONUNBUFFERED=1

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=3)" || exit 1

CMD ["python", "-m", "ferrix_search.server"]
