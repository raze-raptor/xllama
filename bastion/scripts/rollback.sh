#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Undo install.sh. Models are kept unless --purge-models; apt packages that
# install.sh added are removed only with --purge-packages (others may now use them).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=common.sh
. "$here/common.sh"
purge_models=0 purge_pkgs=0
for a in "$@"; do
    case $a in
    --purge-models) purge_models=1 ;;
    --purge-packages) purge_pkgs=1 ;;
    *) echo "unknown option $a" >&2; exit 2 ;;
    esac
done
if systemctl list-unit-files bastion-rpc.service >/dev/null 2>&1; then
    sudo systemctl disable --now bastion-rpc.service || true
    sudo rm -f /etc/systemd/system/bastion-rpc.service
    sudo systemctl daemon-reload
fi
sudo rm -rf /etc/bastion /var/cache/bastion-rpc /var/cache/private/bastion-rpc
if ((purge_pkgs)) && [[ -s $BASTION_ROOT/apt-installed.txt ]]; then
    # shellcheck disable=SC2046
    sudo apt-get remove -y $(cat "$BASTION_ROOT/apt-installed.txt")
fi
if ((purge_models)); then
    sudo rm -rf "$BASTION_ROOT"
else
    find "$BASTION_ROOT" -mindepth 1 -maxdepth 1 ! -name models -exec sudo rm -rf {} +
fi
echo "rolled back. kept: $( ((purge_models)) && echo nothing || echo "$BASTION_MODELS")"
