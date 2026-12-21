# syntax=docker/dockerfile:1
# ---------- Stage 1: build a virtualenv with all Python dependencies ----------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
# CPU-only torch comes from the PyTorch index listed in requirements.txt.
# Optional: behind a TLS-inspecting proxy, pass its CA bundle as a build secret
#   docker build --secret id=extra_ca,src=proxy-ca.pem .
# The secret is only mounted for this step and is never stored in the image.
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then \
      cat /etc/ssl/certs/ca-certificates.crt /run/secrets/extra_ca > /tmp/ca-bundle.pem \
      && export PIP_CERT=/tmp/ca-bundle.pem; \
    fi \
    && pip install -r requirements.txt \
    && rm -f /tmp/ca-bundle.pem \
    && find /opt/venv -type d -name "__pycache__" -prune -exec rm -rf {} + \
    && find /opt/venv -type d -name "tests" -path "*site-packages/*/tests" -prune -exec rm -rf {} +

# MediaPipe pulls in JAX (+ SciPy) for features this app does not use; face detection works without
# them, and removing them saves ~400 MB (verified by the Docker smoke test in CI).
RUN pip uninstall -y jax jaxlib scipy

# ---------- Stage 2: slim runtime image ----------
FROM python:3.11-slim AS runtime

# Set to "true" to download the model weights into the image at build time.
ARG PRELOAD_MODEL=false

# Shared libraries needed by OpenCV / MediaPipe.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/home/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app .streamlit/ .streamlit/
COPY --chown=app:app src/ src/
COPY --chown=app:app samples/ samples/
COPY --chown=app:app app.py ./

USER app
RUN mkdir -p "$HF_HOME" \
    && if [ "$PRELOAD_MODEL" = "true" ]; then \
         python -c "from emotion_insights.emotion_classifier import HFEmotionClassifier; HFEmotionClassifier.from_pretrained()"; \
       fi

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).status == 200 else 1)"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
