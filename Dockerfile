FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv/agenthub
# bubblewrap provides namespace isolation for untrusted code execution.
# The worker container needs unprivileged user namespaces enabled on
# the host (kernel.unprivileged_userns_clone=1); prefer that over
# --privileged, which would defeat the isolation boundary.
RUN apt-get update && apt-get install -y --no-install-recommends bubblewrap \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --no-cache-dir .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
