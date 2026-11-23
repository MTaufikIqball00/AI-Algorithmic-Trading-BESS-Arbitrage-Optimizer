FROM python:3.10-slim

# OpenMP runtime (libgomp1) required by LightGBM / XGBoost on Debian slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
# Install CPU-only PyTorch wheel first to avoid pulling large CUDA runtime libraries
RUN pip install --no-cache-dir "torch>=2.0.1,<2.6.0" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY ml_service ./ml_service
COPY solar_pv ./solar_pv
COPY data ./data
COPY pytest.ini ./

ENV PYTHONPATH=/app:/app/ml_service
ENV PYTHONUNBUFFERED=1

EXPOSE 8231

CMD ["uvicorn", "service:app", "--app-dir", "/app/ml_service", "--host", "0.0.0.0", "--port", "8231"]
