#!/usr/bin/env bash
# Copyright (c) 2024 Gianluca Mazza
# SPDX-License-Identifier: MIT
# Shared paths for the Bastion scripts. Sourced, not run.
# shellcheck disable=SC2034
BASTION_ROOT=${BASTION_ROOT:-/opt/bastion}
BASTION_RESULTS=${BASTION_RESULTS:-$HOME/bastion-results}
BASTION_MODELS=${BASTION_MODELS:-$BASTION_ROOT/models}
# Stop a benchmark and wait when the package is hotter than this (milli-degrees C).
BASTION_MAX_TEMP=${BASTION_MAX_TEMP:-90000}
BASTION_COOL_TEMP=${BASTION_COOL_TEMP:-55000}

pkg_temp() { # hottest thermal zone, milli-degrees C; 0 when none is readable
    local t=0 z v
    for z in /sys/class/thermal/thermal_zone*/temp; do
        v=$(cat "$z" 2>/dev/null) || continue
        ((v > t)) && t=$v
    done
    echo "$t"
}

wait_cool() { # bench fairness: every run starts from the same temperature
    local t
    while t=$(pkg_temp) && ((t > BASTION_COOL_TEMP)); do
        echo "cooling: $((t / 1000))C > $((BASTION_COOL_TEMP / 1000))C" >&2
        sleep 10
    done
}
