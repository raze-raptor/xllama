#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Install Bastion's inference toolchain under /opt/bastion. Nothing outside it is
# changed except apt packages (each newly installed one is recorded for rollback.sh)
# and, with --service, one systemd unit and /etc/bastion.
#
#   install.sh [--ref <llama.cpp commit>] [--no-vulkan] [--sycl] [--openvino] [--service]
#
# --ref defaults to xllama's llama.cpp pin, so the RPC protocol matches the
# coordinator and the Xbox worker. Change it on both sides or neither.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"
REF=8642541b255bfb5dc39cd351a178be09013a55d6
vulkan=1 sycl=0 ov=0 service=0
while (($#)); do
    case $1 in
    --ref) REF=$2; shift ;;
    --no-vulkan) vulkan=0 ;;
    --sycl) sycl=1 ;;
    --openvino) ov=1 ;;
    --service) service=1 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done

pkgs=(git cmake build-essential pkg-config ccache clinfo intel-opencl-icd libze1
    libze-intel-gpu1 intel-gpu-tools lm-sensors iperf3 iputils-ping sysbench dmidecode iw python3-venv)
((vulkan)) && pkgs+=(libvulkan-dev glslc vulkan-tools mesa-vulkan-drivers)
sudo mkdir -p "$BASTION_ROOT" "$BASTION_MODELS"
sudo chown "$USER": "$BASTION_ROOT" "$BASTION_MODELS"
sudo apt-get update
for p in "${pkgs[@]}"; do
    dpkg-query -W -f='${Status}' "$p" 2>/dev/null | grep -q 'install ok installed' && continue
    # One package at a time: a name missing from 26.04 must not block the rest.
    if sudo apt-get install -y --no-install-recommends "$p"; then
        echo "$p" >>"$BASTION_ROOT/apt-installed.txt"
    else
        echo "WARN: $p not installed" | tee -a "$BASTION_ROOT/install-warnings.txt" >&2
    fi
done

src=$BASTION_ROOT/src/llama.cpp
[[ -d $src/.git ]] || git clone https://github.com/ggml-org/llama.cpp "$src"
git -C "$src" fetch origin "$REF" && git -C "$src" checkout --detach "$REF"
# Bastion's own kernel patches (patches/README in the report). Skip any already applied.
for p in "$here"/../patches/0*.patch; do
    git -C "$src" apply --check -R "$p" 2>/dev/null && continue
    git -C "$src" apply "$p"
done

build() { # name, cmake flags...
    local name=$1
    shift
    cmake -S "$src" -B "$BASTION_ROOT/build-$name" -DCMAKE_BUILD_TYPE=Release \
        -DGGML_RPC=ON -DLLAMA_CURL=OFF -DGGML_CCACHE=ON "$@"
    cmake --build "$BASTION_ROOT/build-$name" -j"$(nproc)" \
        --target llama-bench llama-cli llama-server ggml-rpc-server
    ln -sfn "$BASTION_ROOT/build-$name/bin" "$BASTION_ROOT/$name"
}
# GGML_NATIVE picks up AVX-512 + VNNI on the i7-1165G7.
build cpu -DGGML_NATIVE=ON
((vulkan)) && build vulkan -DGGML_NATIVE=ON -DGGML_VULKAN=ON
if ((sycl)); then
    [[ -f /opt/intel/oneapi/setvars.sh ]] || { echo "oneAPI not found in /opt/intel/oneapi" >&2; exit 1; }
    # shellcheck disable=SC1091
    (. /opt/intel/oneapi/setvars.sh && build sycl -DGGML_SYCL=ON -DGGML_SYCL_F16=ON \
        -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx)
fi
if ((ov)); then
    python3 -m venv "$BASTION_ROOT/ov"
    "$BASTION_ROOT/ov/bin/pip" install --upgrade openvino-genai huggingface_hub
fi
echo "$REF" >"$BASTION_ROOT/llama-ref.txt"

if ((service)); then
    sudo mkdir -p /etc/bastion
    [[ -f /etc/bastion/rpc.env ]] || sudo cp "$here/../systemd/rpc.env" /etc/bastion/rpc.env
    sudo cp "$here/../systemd/bastion-rpc.service" /etc/systemd/system/
    sudo systemctl daemon-reload
    echo "unit installed, not started: edit /etc/bastion/rpc.env, then"
    echo "  sudo systemctl enable --now bastion-rpc"
fi
echo "done. builds:" "$BASTION_ROOT"/build-*
