# Coordinator image. Runtime deps only (dev tooling stays out of the image).
# Pin the base by digest in your registry pipeline: FROM python:3.12-slim@sha256:<digest>
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.7.4 /uv /usr/local/bin/uv
WORKDIR /srv
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev
COPY app ./app
ENV PATH="/srv/.venv/bin:$PATH"
# Rooms live in process memory, so run exactly one instance (see README, "Scaling limits").
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
