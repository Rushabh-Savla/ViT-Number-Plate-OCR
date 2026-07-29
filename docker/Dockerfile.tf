FROM nvcr.io/nvidia/tensorflow:24.06-tf2-py3

# -----------------------------------------------------------------------------
# Build arguments
# -----------------------------------------------------------------------------

ARG USERNAME=rushabh
ARG UID=1000
ARG GID=1000

# -----------------------------------------------------------------------------
# Environment
# -----------------------------------------------------------------------------

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /workspace

# -----------------------------------------------------------------------------
# Linux packages
# -----------------------------------------------------------------------------

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        sudo \
        git \
        curl \
        wget \
        vim \
        nano \
        build-essential \
        bash-completion \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgl1 && \
    rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# Create user
# -----------------------------------------------------------------------------

RUN groupadd -g ${GID} ${USERNAME} && \
    useradd \
        --uid ${UID} \
        --gid ${GID} \
        --create-home \
        --shell /bin/bash \
        ${USERNAME} && \
    usermod -aG sudo ${USERNAME} && \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" >/etc/sudoers.d/${USERNAME}

# -----------------------------------------------------------------------------
# Python
# -----------------------------------------------------------------------------

RUN python -m pip install --upgrade \
    pip \
    setuptools \
    wheel

# -----------------------------------------------------------------------------
# Python packages
# -----------------------------------------------------------------------------

COPY docker/requirements-tf.txt /tmp/requirements.txt

RUN pip install \
    --no-cache-dir \
    -r /tmp/requirements.txt

# -----------------------------------------------------------------------------
# Entrypoint
# -----------------------------------------------------------------------------

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh

RUN chmod +x /usr/local/bin/entrypoint.sh

# -----------------------------------------------------------------------------
# User
# -----------------------------------------------------------------------------

USER ${USERNAME}

ENV HOME=/home/${USERNAME}

WORKDIR /workspace

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]

CMD ["bash"]