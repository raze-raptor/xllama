#!/usr/bin/env bash
# start|stop a loopback-only llama-server split over the Xbox RPC worker, with a memory/swap monitor.
#   rpc-server-session.sh start <name> <model> <ngl> <ctx> [extra args...]
#   rpc-server-session.sh stop <name>
set -u
cd "$(dirname "$0")/.."
mkdir -p runs
op=$1; name=$2
if [ "$op" = start ]; then
  model=$3; ngl=$4; ctx=$5; shift 5
  nohup bash -c 'while :; do read -r si so < <(vmstat 1 2 | tail -1 | awk "{print \$7, \$8}"); echo "$(date +%T) avail_mb=$(free -m | awk "/Mem:/{print \$7}") swap_used_mb=$(free -m | awk "/Swap:/{print \$3}") si=$si so=$so rss_kb=$(ps -o rss= -C llama-server | head -1)"; done' > runs/$name.mon 2>&1 &
  echo $! > runs/$name.mon.pid
  GGML_RPC_TIMEOUT_MS=120000 nohup ./build/rpc/bin/llama-server -m "$model" --rpc 192.168.0.141:50052 -ngl "$ngl" -c "$ctx" -t 4 \
    --host 127.0.0.1 --port 8099 -np 1 --no-warmup -v "$@" > runs/$name.log 2>&1 &
  echo $! > runs/$name.pid
  t0=$(date +%s)
  until curl -s -m3 127.0.0.1:8099/health | grep -q '"ok"'; do
    kill -0 "$(cat runs/$name.pid)" 2>/dev/null || { echo "server exited"; tail -5 runs/$name.log; exit 1; }
    sleep 3
  done
  echo "ready after $(( $(date +%s) - t0 )) s"
  grep -E "offloaded|model buffer size|KV buffer size|compute buffer size =" runs/$name.log | tail -6
else
  kill "$(cat runs/$name.pid)" 2>/dev/null; sleep 3; kill "$(cat runs/$name.mon.pid)" 2>/dev/null
  echo stopped
fi
