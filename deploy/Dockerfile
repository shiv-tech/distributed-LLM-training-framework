# syntax=docker/dockerfile:1
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS gpu
ARG DEBIAN_FRONTEND=noninteractive
ARG CUDA_ARCHS="75;80;86;89;90"
ARG REVISION=unknown
ENV TITANTRAIN_REVISION=${REVISION} PATH=/opt/titan/bin:$PATH PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-dev python3-venv g++ ca-certificates libnuma1 libgomp1 && \
    rm -rf /var/lib/apt/lists/* && python3 -m venv /opt/titan
WORKDIR /opt/titantrain
COPY pyproject.toml README.md LICENSE CMakeLists.txt ./
COPY src src
COPY native native
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128 && \
    pip install ".[native,monitor,storage]" && \
    cmake -S . -B build -G Ninja -DBUILD_TESTING=OFF -DTITANTRAIN_CUDA=ON \
      -DTITANTRAIN_CUBLASLT=ON -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
      -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" && \
    cmake --build build --parallel 2 && cmake --install build --prefix "$(python -c 'import site;print(site.getsitepackages()[0])')"
COPY configs configs
COPY examples/corpus examples/corpus
COPY scripts scripts
RUN useradd --uid 10001 --create-home trainer && mkdir runs && chown trainer runs
USER trainer
CMD ["titantrain","train","-c","configs/debug.toml"]

FROM node:22-bookworm-slim AS ui
WORKDIR /console
COPY LICENSE /LICENSE
COPY web/package*.json ./
RUN --mount=type=cache,target=/root/.npm npm ci
COPY web .
RUN npm run build

FROM python:3.12-slim-bookworm AS cpu
ARG REVISION=unknown
ENV TITANTRAIN_REVISION=${REVISION} PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
WORKDIR /opt/titantrain
COPY pyproject.toml README.md LICENSE ./
COPY src src
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install . prometheus-client
COPY configs configs
COPY examples/corpus examples/corpus
RUN useradd --uid 10001 --create-home trainer && mkdir runs && chown trainer runs
USER trainer
CMD ["titantrain","train","-c","configs/debug.toml"]

FROM cpu AS console
USER root
RUN --mount=type=cache,target=/root/.cache/pip pip install ".[server]"
COPY --from=ui /console/dist /opt/console
USER trainer
EXPOSE 8123
CMD ["titantrain","serve","--ui","/opt/console","--host","0.0.0.0"]
