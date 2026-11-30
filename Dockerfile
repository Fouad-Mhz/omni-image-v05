# Base image pinned by digest (linux/amd64 manifest of nvidia/cuda:12.8.1-runtime-ubuntu24.04).
# Ubuntu 24.04 ships Python 3.12.3, which matches the cp312 wheels of the lock files.
ARG BASE_IMAGE=nvidia/cuda:12.8.1-runtime-ubuntu24.04@sha256:828c4d878adcaa4265d80c95d8ec877149b49bb2419a4cf3bb6aa889bbb7ca2e
FROM --platform=linux/amd64 ${BASE_IMAGE}

ARG SOURCE_REPO=""
LABEL org.opencontainers.image.source="${SOURCE_REPO}" \
      org.opencontainers.image.description="Python 3.12 + torch 2.7.1 cu128, six virtualenvs sharing one torch"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# System packages: python3 + venv (ships pip through ensurepip), libgomp1 (OpenMP: lightgbm, xgboost), ca-certificates (https for pip and the model hub), zstd.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv libgomp1 ca-certificates zstd \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /opt/v05/info /opt/v05/venvs \
 && dpkg-query -W -f='${Package}\t${Version}\n' > /opt/v05/info/DPKG.tsv \
 && python3 --version > /opt/v05/info/PYTHON_VERSION.txt

# Shared base: torch + CUDA wheels + pure-Python deps common to all six virtualenvs, installed ONCE
# into /opt/v05/base (a plain venv used only as an install location). Every virtualenv reaches it through a .pth file.
COPY locks/LOCK_base.txt /opt/v05/locks/LOCK_base.txt
RUN python3 -m venv /opt/v05/base \
 && /opt/v05/base/bin/pip install --require-hashes --no-deps -r /opt/v05/locks/LOCK_base.txt \
 && /opt/v05/base/bin/pip freeze > /opt/v05/info/PIP_FREEZE_base.txt

# One virtualenv per family; each installs only what is not in the shared base (hashes required, no resolver).
COPY locks/ /opt/v05/locks/
COPY scripts/ /opt/v05/tools/
RUN chmod +x /opt/v05/tools/*.sh
RUN /opt/v05/tools/build_venv.sh main
RUN /opt/v05/tools/build_venv.sh tabpfn
RUN /opt/v05/tools/build_venv.sh kumo
RUN /opt/v05/tools/build_venv.sh serie-a
RUN /opt/v05/tools/build_venv.sh serie-b
# TabPFN 3.5 (study only: non-commercial model licence). Weights are NOT in the image (public image); the launcher downloads them on the instance.
RUN /opt/v05/tools/build_venv.sh tabpfn35

# Compatibility link (old path venv/bin) and checks: one torch, shared by every environment.
RUN ln -s venvs/main /opt/v05/venv \
 && { python3 /opt/v05/tools/check_shared.py > /opt/v05/info/CHECK_SHARED.txt; rc=$?; cat /opt/v05/info/CHECK_SHARED.txt; exit $rc; }

ENV V05_VENVS=/opt/v05/venvs
WORKDIR /workspace
