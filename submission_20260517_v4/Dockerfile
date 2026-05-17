# KDD Cup 2026 — DataAgent-Bench submission
#
# Build (replace <team_id> and <N>):
#   docker build --platform linux/amd64 -t <team_id>:v<N> .
#
# Export for submission:
#   docker save <team_id>:v<N> | gzip > <team_id>_v<N>.tar.gz
#
# Local smoke test (mounts a sample task directory):
#   docker run --rm \
#     -v $(pwd)/code/data/public/input:/input:ro \
#     -v $(pwd)/local_output:/output:rw \
#     -v $(pwd)/local_logs:/logs:rw \
#     -e MODEL_API_URL=https://openrouter.ai/api/v1 \
#     -e MODEL_API_KEY=$OPENROUTER_API_KEY \
#     -e MODEL_NAME=qwen/qwen3.5-35b-a3b \
#     <team_id>:v<N>

FROM --platform=linux/amd64 python:3.11-slim

# System dependencies kept minimal. `gcc` is included so pip can build any
# wheels that fall through to source build; remove if image size becomes
# critical (current uncompressed: ~400 MB).
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy the framework code. /input, /output, /logs are mount points provided by
# the eval harness — we do NOT copy data into the image.
COPY code/ /app/code/

# Unbuffered stdout so `docker run` logs flush in real time.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app/code

# Single entrypoint. Iterates /input/task_<id>/ directories, writes
# /output/task_<id>/prediction.csv, and writes /logs/summary.json plus per-task
# trace.json. See experiments/submit.py for the tunables.
ENTRYPOINT ["python", "-m", "experiments.submit"]
