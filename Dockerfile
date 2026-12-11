FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
    TORCH_HOME=/cache/torch INSPECTAI_REGISTRY=/state/registry.json \
    INSPECTAI_HISTORY=/state/history.sqlite3
WORKDIR /app
RUN groupadd -g 10001 inspectai && useradd -u 10001 -g 10001 -m inspectai \
    && mkdir -p /state /cache/torch /app/runs/station \
    && chown -R inspectai:inspectai /state /cache /app
COPY requirements.txt requirements-dev.txt ./
RUN python -m pip install -r requirements.txt \
    && python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
COPY --chown=inspectai:inspectai inspectai inspectai
COPY --chown=inspectai:inspectai scripts scripts
USER inspectai
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=5 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/station/products',timeout=2).read()"
CMD ["uvicorn", "inspectai.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
