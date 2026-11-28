# Build on Linux amd64; CUDA extensions are compiled during image construction.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS dependencies
LABEL org.opencontainers.image.source=https://github.com/wengeezhang/QoreRL

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    NVTE_FRAMEWORK=pytorch \
    NVTE_CUDA_ARCHS=100 \
    MAX_JOBS=2 \
    NVCC_THREADS=1 \
    FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE \
    UV_LINK_MODE=copy \
    HF_HOME=/opt/qorerl/model-cache
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl git build-essential python3 python3-venv libnuma1 libsndfile1 openssh-server \
    && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*
RUN python3 -m venv /opt/bootstrap \
    && /opt/bootstrap/bin/pip install --no-cache-dir uv==0.12.3
ENV PATH=/opt/bootstrap/bin:${PATH}
WORKDIR /opt/QoreRL
COPY environments/b200 /opt/QoreRL/environments/b200
COPY scripts/b200/install.sh scripts/b200/split_lock.py /opt/QoreRL/scripts/b200/
RUN --mount=type=cache,target=/root/.cache/uv bash scripts/b200/install.sh /opt/qorerl/envs learner
RUN --mount=type=cache,target=/root/.cache/uv bash scripts/b200/install.sh /opt/qorerl/envs rollout

FROM dependencies AS runtime
ARG SOURCE_REVISION=unknown
ENV QORERL_SOURCE_REVISION=${SOURCE_REVISION}
LABEL org.opencontainers.image.revision=${SOURCE_REVISION}
COPY pyproject.toml /opt/QoreRL/
COPY qorerl /opt/QoreRL/qorerl
COPY scripts/b200 /opt/QoreRL/scripts/b200
RUN uv pip install --python /opt/qorerl/envs/learner/bin/python --no-deps --no-build-isolation -e . \
    && uv pip install --python /opt/qorerl/envs/rollout/bin/python --no-deps --no-build-isolation -e . \
    && dpkg-query -W > /opt/qorerl/envs/os-packages.txt \
    && printf '%s\n' "$SOURCE_REVISION" > /opt/QoreRL/.source-revision
RUN /opt/qorerl/envs/learner/bin/python scripts/b200/experiment.py download
# This must work without network or a GPU. /workspace mounts cannot hide the model cache.
RUN --network=none /opt/qorerl/envs/learner/bin/python scripts/b200/check_image.py --role learner \
    && /opt/qorerl/envs/rollout/bin/python scripts/b200/check_image.py --role rollout
EXPOSE 22
CMD ["bash", "/opt/QoreRL/scripts/b200/start.sh"]
