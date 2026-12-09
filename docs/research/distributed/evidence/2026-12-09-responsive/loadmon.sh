#!/bin/bash
# every 5 s: elapsed, llama-server disk read MiB, MiB sent to Xbox / PC tunnel
t0=$(date +%s); while true; do p=$(pgrep -x llama-server); [ -z "$p" ] && { sleep 1; continue; }
rd=$(awk '/^read_bytes/{print int($2/1048576)}' /proc/$p/io 2>/dev/null)
x=$(ss -tin state established "( dport = :50052 )" | grep -oE "bytes_acked:[0-9]+" | head -1 | cut -d: -f2)
c=$(ss -tin state established "( dport = :50070 )" | grep -oE "bytes_acked:[0-9]+" | head -1 | cut -d: -f2)
echo "$(( $(date +%s)-t0 )) disk=$rd xbox=$(( ${x:-0}/1048576 )) pc=$(( ${c:-0}/1048576 ))"; sleep 5; done
