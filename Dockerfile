FROM pytorch/pytorch:2.12.0-cuda13.2-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y \
    libglib2.0-0 libgl1 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./

RUN sed '/^torchreid==/d' requirements.txt > /tmp/requirements-base.txt && \
    python -m pip install --break-system-packages --no-cache-dir \
        --only-binary=:all: -r /tmp/requirements-base.txt && \
    python -m pip install --break-system-packages --no-cache-dir --no-deps \
        torchreid==0.2.5

RUN python -m pip install --break-system-packages --no-cache-dir \
        --no-deps \
        --index-url https://pypi.nvidia.com \
        --extra-index-url https://pypi.org/simple \
        tensorrt-cu13-bindings==10.13.3.9 \
        tensorrt-cu13-libs==10.13.3.9 \
        tensorrt-cu13==10.13.3.9

RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 --create-home \
        --home-dir /home/appuser --shell /usr/sbin/nologin appuser && \
    mkdir -p /app/models && \
    chown -R 10001:10001 /app /home/appuser

COPY tools/ /tmp/tools/
RUN python /tmp/tools/generate_patched_is_msgs.py /app/is_msgs

COPY --chown=10001:10001 src/ /app/

ENV YOLO_CONFIG_DIR=/tmp

USER 10001:10001

# Execução padrão da imagem: prepara o formato escolhido em MODEL_FORMAT antes
# de iniciar o detector. No Kubernetes, o init container faz essa preparação
# usando o PVC e o container principal inicia diretamente em inferência.
CMD ["/bin/sh", "-ec", "python /app/main.py --mode verify-model && exec python /app/main.py --mode inference"]
# To build the Docker image, run:
# docker build -t 10.10.50.125:5000/is-person-detector:2.1.2-osnet-embedding .
# docker push 10.10.50.125:5000/is-person-detector:2.1.2-osnet-embedding
