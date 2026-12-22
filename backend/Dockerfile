FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

ARG PREFETCH_RERANKER_MODEL=true
RUN mkdir -p /app/.cache/fastembed /app/.cache/huggingface && \
    if [ "$PREFETCH_RERANKER_MODEL" = "true" ]; then \
      python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder(model_name='Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/app/.cache/fastembed')"; \
    fi

COPY . .

RUN mkdir -p /app/uploads

RUN chmod +x start.sh && sed -i 's/\r$//' start.sh

EXPOSE 10000

CMD ["sh", "start.sh"]
