#!/usr/bin/env bash
# Run a llama.cpp command on Bastion while sampling memory/swap each second.
#   rpc-run-monitored.sh <name> <cmd...>   -> runs/<name>.{out,err,mon}
set -u
name=$1; shift; mkdir -p runs
( while :; do
    read -r si so < <(vmstat 1 2 | tail -1 | awk '{print $7, $8}')
    echo "$(date +%T) avail_mb=$(free -m | awk '/Mem:/{print $7}') swap_used_mb=$(free -m | awk '/Swap:/{print $3}') si=$si so=$so"
  done ) > runs/$name.mon &
mon=$!
/usr/bin/time -v "$@" > runs/$name.out 2> runs/$name.err; rc=$?
kill $mon
echo "rc=$rc"
echo "min avail_mb: $(grep -o 'avail_mb=[0-9]*' runs/$name.mon | cut -d= -f2 | sort -n | head -1)  max swap_used_mb: $(grep -o 'swap_used_mb=[0-9]*' runs/$name.mon | cut -d= -f2 | sort -n | tail -1)  total si: $(grep -o ' si=[0-9]*' runs/$name.mon | cut -d= -f2 | paste -sd+ | bc)  total so: $(grep -o ' so=[0-9]*' runs/$name.mon | cut -d= -f2 | paste -sd+ | bc)"
grep -E "Maximum resident|Elapsed" runs/$name.err
