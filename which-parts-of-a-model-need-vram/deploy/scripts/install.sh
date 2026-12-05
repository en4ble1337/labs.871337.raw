#!/bin/bash
set -x
export DEBIAN_FRONTEND=noninteractive
apt-get install -y --no-install-recommends build-essential git ninja-build libcurl4-openssl-dev pkg-config fio python3-venv python3-pip wget ca-certificates libssl-dev
apt-get install -y --no-install-recommends cuda-toolkit-12-9
python3 -m venv /opt/buildvenv && /opt/buildvenv/bin/pip install -q -U pip cmake
echo INSTALL_EXIT=$?
