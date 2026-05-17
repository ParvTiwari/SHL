# Optional Dockerfile. Render's Python runtime works without this, but
# Fly.io / Hugging Face Spaces / any container host can build from it.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000

WORKDIR /app

# Install deps first to leverage Docker layer caching.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Then the application code and pre-scraped catalog.
COPY app/ ./app/
COPY data/ ./data/

EXPOSE 8000

# Use shell form so $PORT expansion works on platforms like Fly/Render.
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
