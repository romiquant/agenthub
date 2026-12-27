FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv/agenthub
# gVisor (runsc) provides kernel isolation for untrusted multi-tenant
# code execution: tenant syscalls hit gVisor's user-space kernel, never
# the host kernel directly. Pinned release; bump deliberately.
ARG RUNSC_VERSION=20251215.0
ARG TARGETARCH
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && arch=$(case "$TARGETARCH" in amd64) echo x86_64;; arm64) echo aarch64;; *) echo x86_64;; esac) \
    && curl -fsSL -o /usr/local/bin/runsc \
       "https://storage.googleapis.com/gvisor/releases/release/${RUNSC_VERSION}/${arch}/runsc" \
    && chmod +x /usr/local/bin/runsc \
    && apt-get purge -y curl && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --no-cache-dir ".[agent-langgraph,observability,feishu]"
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
