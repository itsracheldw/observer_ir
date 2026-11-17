# Observer IR release candidate: retrieval, conversational agent, inference service, evaluation.
# The real data is NOT in the image: docker-compose.yml mounts ./data/Tables read-only at run time.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt requirements-dense.txt requirements.lock ./
# WITH_DENSE=1 adds sentence-transformers (CPU PyTorch) for the MiniLM / bge / e5 / cross-encoder systems
ARG WITH_DENSE=0
RUN pip install -r requirements.txt -c requirements.lock \
 && if [ "$WITH_DENSE" = "1" ]; then pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dense.txt; fi

COPY core core
COPY app app
COPY eval eval
COPY tests tests
COPY scripts scripts
COPY models models
COPY data/golden_set.jsonl data/agent_conversations.jsonl data/

RUN useradd --create-home observer && mkdir -p data/Tables logs results && chown -R observer /app
USER observer

ENV OBSERVER_SYSTEM=observer_ltr \
    OBSERVER_LLM=ollama:qwen2.5:7b \
    OLLAMA_HOST=http://ollama:11434 \
    OBSERVER_ALLOWED_HOSTS=127.0.0.1,localhost
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=8)"
CMD ["uvicorn", "app.service:app", "--host", "0.0.0.0", "--port", "8000"]
