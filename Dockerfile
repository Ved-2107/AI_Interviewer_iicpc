# Evidence-Grounded AI Interviewer - Docker Image
# Build: docker build -t submission .
# Run:   docker run --rm -i --network none -v /data:/data:ro submission

# Build stage: CUDA 12.1.1 devel (for any source fallback build targeting Turing sm_75 / T4)
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    build-essential \
    cmake \
    ninja-build \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3.11 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --upgrade pip setuptools wheel scikit-build-core \
    && CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75" \
       FORCE_CMAKE=0 \
       pip install --no-cache-dir \
       --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cu121 \
       -r /tmp/requirements.lock

# Runtime stage: slim CUDA 12.1.1 runtime image
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 AS final

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:/home/interviewer/.local/bin:${PATH}" \
    HOME="/home/interviewer"

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    git \
    curl \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1 \
    && groupadd -r interviewer \
    && useradd -r -g interviewer -m -d /home/interviewer -s /bin/bash interviewer \
    && git config --system --add safe.directory '*'

COPY --from=builder /opt/venv /opt/venv

# Download and SHA-256 verify Apache-2.0 GGUF model weights at build time
ENV MODEL_URL="https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
ENV MODEL_SHA256="cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046"
ENV INTERVIEWER_MODEL_PATH="/opt/models/model.gguf"

RUN mkdir -p /opt/models \
    && curl -fsSL -L -o /opt/models/model.gguf "${MODEL_URL}" \
    && echo "${MODEL_SHA256}  /opt/models/model.gguf" | sha256sum -c - \
    && chown -R interviewer:interviewer /opt/models

WORKDIR /app
COPY --chown=interviewer:interviewer pyproject.toml /app/pyproject.toml
COPY --chown=interviewer:interviewer requirements.lock /app/requirements.lock
COPY --chown=interviewer:interviewer interviewer/ /app/interviewer/
COPY --chown=interviewer:interviewer adapters/ /app/adapters/
COPY --chown=interviewer:interviewer models/MODELS.md /app/models/MODELS.md

RUN pip install --no-cache-dir --no-deps -e /app \
    && mkdir -p /tmp/interviewer \
    && chown -R interviewer:interviewer /tmp/interviewer /app

USER interviewer
WORKDIR /app

# Entrypoint: single-line JSON protocol on stdin/stdout; all logs strictly on stderr
ENTRYPOINT ["python3", "-u", "/app/adapters/stdio_main.py"]
