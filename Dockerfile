# Multi-stage: build the React bundle with Node, then serve everything from
# a single FastAPI process. One container, one port, one URL for evaluators.

FROM node:20-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app

# Hugging Face Spaces runs the container as a non-root user.
RUN useradd -m -u 1000 appuser

COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/app ./app
COPY backend/eval ./eval
COPY backend/data/raw/indian_recipes.json ./data/raw/indian_recipes.json
COPY --from=ui /ui/dist ./static

# Prebuilt artifacts are baked in at image build time when present, so the
# container starts in seconds instead of reprocessing 220k rows on boot.
COPY backend/data/processed ./data/processed

RUN chown -R appuser:appuser /app
USER appuser

ENV DATA_DIR=/app/data/processed \
    STATIC_DIR=/app/static \
    PORT=7860

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
