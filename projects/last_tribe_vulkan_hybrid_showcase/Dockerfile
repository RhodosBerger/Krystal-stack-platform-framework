FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md MONETIZATION_PLAN.md ./
COPY schemas ./schemas
COPY krystal_kernel ./krystal_kernel
COPY krystal_web_hub ./krystal_web_hub
COPY projects/last_tribe_vulkan_hybrid_showcase ./projects/last_tribe_vulkan_hybrid_showcase
COPY scripts ./scripts
COPY docs/architecture ./docs/architecture
COPY docs/assets ./docs/assets

RUN pip install --no-cache-dir numpy trimesh pytest

EXPOSE 8080

HEALTHCHECK --interval=20s --timeout=5s --start-period=5s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8080/api/showcase/mode_showcase || exit 1

CMD ["python", "krystal_web_hub/server.py"]
