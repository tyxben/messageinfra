FROM python:3.11-slim

WORKDIR /app

# System deps for aiosqlite and feedparser
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy and install deps
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir -e ".[server]"

# Data directory for SQLite
RUN mkdir -p /data
ENV MESSAGEINFRA_DB=/data/messageinfra.db

# Default env vars
ENV MESSAGEINFRA_TOPICS=ai,tech,agent_safety
ENV MESSAGEINFRA_INTERVAL_MINUTES=120

EXPOSE 9990

CMD ["uvicorn", "messageinfra.server:app", "--host", "0.0.0.0", "--port", "9990"]
