# CUDA 12.4 Ubuntu 22.04 runtime image (Linux + Windows WSL2 ready)
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3

WORKDIR /app
COPY dist/invram_run-*-cp311-*.whl /tmp/

RUN python3 -m pip install --upgrade pip \
    && python3 -m pip install torch --index-url https://download.pytorch.org/whl/cu124 \
    && python3 -m pip install /tmp/invram_run-*-cp311-*.whl \
    && rm -f /tmp/invram_run-*.whl

EXPOSE 8088
ENTRYPOINT ["invram-run"]
CMD ["doctor"]
