FROM python:3.11-slim AS backend

WORKDIR /app
RUN pip install --no-cache-dir uv

COPY pyproject.toml .
COPY src/ src/
RUN uv pip install --system -e ".[dev]"
RUN python -m spacy download en_core_web_sm

FROM node:20-slim AS frontend
WORKDIR /web
COPY web/package.json web/pnpm-lock.yaml* ./
RUN corepack enable && pnpm install --frozen-lockfile 2>/dev/null || npm install
COPY web/ .
RUN npm run build

FROM python:3.11-slim
WORKDIR /app

COPY --from=backend /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=backend /usr/local/bin /usr/local/bin
COPY --from=backend /app /app
COPY --from=frontend /web/dist /app/static

EXPOSE 8000
CMD ["uvicorn", "claimroute.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
