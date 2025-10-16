# serve_app/Dockerfile
FROM python:3.10-slim

WORKDIR /app

# System certs only; add others if needed
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates && rm -rf /var/lib/apt/lists/*

# Copy and install runtime deps
COPY requirements.txt /app/requirements.txt
RUN python -m pip install --upgrade pip \
 && pip config set global.timeout 180 \
 && pip install --no-cache-dir --retries 5 -r /app/requirements.txt


# Copy serving code
COPY serve_app/app.py /app/app.py
COPY fl_sim /app/fl_sim

# Copy the trained model artifact from repo artifacts/
# Assuming artifacts/global_model.pt exists at repo root
COPY artifacts/global_model.pt /app/model.pt

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
