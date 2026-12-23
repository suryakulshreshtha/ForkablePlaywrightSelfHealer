# Pinned Playwright image: the browser bundle and its system fonts ship with it,
# which matters twice over - no CDN fetch at build time on a mirrored registry,
# and identical font rendering, so visual baselines produced here verify here.
# Its tag must match playwright in requirements.txt (1.66.1). CI builds this image
# and launches Chromium in it on every push (.github/workflows/docker.yml).
FROM mcr.microsoft.com/playwright/python:v1.66.1-noble

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    FORKABLE_OFFLINE=1 \
    DO_NOT_TRACK=1 \
    # Reach a host-side Ollama; harmless when nothing is listening, because the
    # agent falls back to the deterministic engine.
    OLLAMA_HOST=http://host.docker.internal:11434

WORKDIR /app

# Dependencies first, from the exact pins, so this slow layer is reused until a pin
# changes. The package itself declares a range (it is a library).
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY . .
# Register the package and its `forkable` command now that src/ is here. A failed
# install fails the build: there is no silent fallback.
RUN pip install --no-cache-dir --no-deps -e .

RUN python -m forkable_ai_agent index
# Run as the image's unprivileged pwuser, not root.
RUN chown -R pwuser:pwuser /app
USER pwuser

EXPOSE 8799

# Default: prove the install works. Override to run the demo or a spec.
CMD ["python", "-m", "pytest", "-q"]
