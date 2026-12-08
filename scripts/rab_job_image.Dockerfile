# The job image for where jobs are containers and the benchmark's own Docker launch is not available: the benchmark's
# image (its docker/Dockerfile) plus what the harness needs beside it. Built by scripts/rab_job_image.sh, which prepares
# this context. Stages: base = episode jobs; services = base + vLLM and depth for the service job; sam3 = services +
# CaP-X's SAM3. The repository is not in the image: jobs read it from shared storage.
ARG BASE=robotagentbench:native
FROM ${BASE} AS base
ARG DEBIAN_FRONTEND=noninteractive
ARG PIP_INDEX_URL
ARG PIP_TRUSTED_HOST

# bubblewrap: the agent's sandbox. vulkan-tools: vulkaninfo, for scripts/rab_job_check.py. git: a URL in pip's way
# below. openssh-server: to get into a job. procps: ps.
RUN apt-get update && apt-get install -y --no-install-recommends \
      bubblewrap vulkan-tools git openssh-server procps \
    && rm -rf /var/lib/apt/lists/*

# The driver's and the environment server's interpreter, then the agent's pinned one, on the benchmark's CPython 3.11.
# pytest is for the checks (AGENTS.md). Nothing of the harness is installed: eval/transfer/run_episode.sh puts src/ on
# the path of the checkout it is run from.
COPY requirements-transfer.txt requirements-student.txt /tmp/captain/
RUN index=""; [ -n "${PIP_INDEX_URL}" ] && index="--index-url ${PIP_INDEX_URL}"; \
    for host in ${PIP_TRUSTED_HOST}; do index="${index} --trusted-host ${host}"; done; \
    /usr/local/bin/python3.11 -m venv /opt/captain/transfer \
 && /opt/captain/transfer/bin/pip install --no-cache-dir ${index} -r /tmp/captain/requirements-transfer.txt pytest \
 && /usr/local/bin/python3.11 -m venv /opt/captain/student \
 && /opt/captain/student/bin/pip install --no-cache-dir ${index} -r /tmp/captain/requirements-student.txt \
 && rm -rf /tmp/captain

# The driver's binary and libraries, where the container runtime mounts them. Isaac Sim renders through Vulkan, which
# needs graphics among the driver's capabilities. The benchmark's own handoff replaces LD_LIBRARY_PATH for the simulator
# and relies on the loader's cache instead, which scripts/rab_job_check.py verifies.
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    PATH=/usr/local/nvidia/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib

# numpy's BLAS kernel: the one the benchmark's registered geometry was computed with, OpenBLAS's SkylakeX kernels
# (AVX-512), which it chooses by itself on Xeon Scalable processors up to Cooperlake. On a newer Xeon (Sapphire Rapids
# was met) it chooses another, whose matrix products differ in the last bit, and the benchmark's own checks then refuse
# its registered support surfaces ("Registered support geometry changed": six of the long tasks could not be restored)
# and its recomposed stains (wipe_table). The kernels need AVX-512, which every Xeon Scalable and every Zen 4 has;
# scripts/rab_cluster.sh puts Haswell's in place of them, for what it starts, where a CPU has none.
ENV OPENBLAS_CORETYPE=SkylakeX

# ---- the service job: the policy and Molmo2-8B (vLLM) and MoGe-2 depth, in one interpreter
FROM base AS services
ARG PIP_INDEX_URL
ARG PIP_TRUSTED_HOST
ARG VLLM_VERSION=0.29.0
ARG TRANSFORMERS_VERSION=5.17
# Gigabytes of CUDA wheels over a slow proxy: pip's cache is a cache mount (BuildKit keeps it from build to build), so
# that a build the network fails starts again with the wheels it has; and every download is tried twenty times, with a
# longer timeout, before pip gives up.
RUN --mount=type=cache,target=/root/.cache/pip \
    index=""; [ -n "${PIP_INDEX_URL}" ] && index="--index-url ${PIP_INDEX_URL}"; \
    for host in ${PIP_TRUSTED_HOST}; do index="${index} --trusted-host ${host}"; done; \
    /usr/local/bin/python3.11 -m venv /opt/captain/services \
 && PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=20 /opt/captain/services/bin/pip install ${index} \
      "vllm==${VLLM_VERSION}" "transformers==${TRANSFORMERS_VERSION}.*" \
      "MoGe @ git+https://github.com/microsoft/MoGe.git@74fbce054ebed49800de42d0ad0e83495065719a" fastapi uvicorn
ENV CAPTAIN_SERVICES_PYTHON=/opt/captain/services/bin/python

# ---- and CaP-X with its sam3 submodule (SAM3, /segment), as its README installs it: uv, Python 3.10, its lock file.
# third_party/manifest.json pins both. The lock is taken as it is (--frozen): an index named for the build (UV_INDEX_URL,
# a mirror) then serves the locked packages, where resolving the lock again would need every directory that the project's
# optional groups name (verl, curobo, ...), of which only sam3 is fetched. Untried so far: the last line refuses the image
# if the service does not import. uv's cache is a cache mount too.
FROM services AS sam3
ARG PIP_INDEX_URL
ARG PIP_TRUSTED_HOST
ARG UV_INDEX_URL
ARG UV_INSECURE_HOST
ARG UV_PYTHON_INSTALL_MIRROR
# A compiler and make for the packages CaP-X's lock takes as source (pyliblzfse, iopath, ...): the benchmark's image has none.
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY capx/ /opt/captain/capx/
RUN --mount=type=cache,target=/root/.cache/pip --mount=type=cache,target=/root/.cache/uv \
    index=""; [ -n "${PIP_INDEX_URL}" ] && index="--index-url ${PIP_INDEX_URL}"; \
    for host in ${PIP_TRUSTED_HOST}; do index="${index} --trusted-host ${host}"; done; \
    [ -n "${UV_INDEX_URL}" ] && export UV_INDEX_URL; [ -n "${UV_INSECURE_HOST}" ] && export UV_INSECURE_HOST; \
    [ -n "${UV_PYTHON_INSTALL_MIRROR}" ] && export UV_PYTHON_INSTALL_MIRROR; \
    PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=20 /usr/local/bin/python3.11 -m pip install ${index} uv \
 && cd /opt/captain/capx \
 && UV_HTTP_TIMEOUT=120 uv python install 3.10 --install-dir /opt/captain/uv/python \
 && UV_HTTP_TIMEOUT=120 UV_PYTHON_INSTALL_DIR=/opt/captain/uv/python uv sync --frozen \
 && .venv/bin/python -c "import capx.serving.launch_sam3_server, sam3.model_builder"
ENV CAPTAIN_CAPX_PYTHON=/opt/captain/capx/.venv/bin/python
