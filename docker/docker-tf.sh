#!/usr/bin/env bash

set -e

IMAGE=vit_npr_tf:latest
CONTAINER=vit_npr_tf

docker run \
    --rm \
    -it \
    --name ${CONTAINER} \
    --gpus all \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -v "$(pwd)":/workspace \
    -w /workspace \
    ${IMAGE}