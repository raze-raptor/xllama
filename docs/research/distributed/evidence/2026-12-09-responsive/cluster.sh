#!/bin/bash
# cluster.sh <fast|q14|big|auto> [port]  - Bastion coordinator launcher with node detection.
# Nodes: Xbox worker 192.168.0.141:50052 (d3d12, gpu_weights_mb=3600, Bastion-only allowlist);
# optional PC Vega: ggml-rpc-server bound to the PC loopback, reverse-SSH-tunnelled to 127.0.0.1:50070.
# A profile whose nodes are down is refused. "auto" picks the best available profile and, if a worker
# is lost mid-run (llama.cpp then refuses to decode until reload), kills the server and relaunches
# with the best profile still available. In-flight requests fail (HTTP 500); no seamless resume.
XBOX=192.168.0.141:50052; PC=127.0.0.1:50070; M=~/xboxai-rpc/models; PORT=${2:-8099}
LOG=~/cluster-srv.log; BIN=~/xboxai-rpc/build/native/bin
# up: TCP connect, then expect silence. A live RPC server waits for a command; a reverse tunnel
# whose target is gone accepts and immediately closes (EOF), which a bare connect test misses.
up(){ python3 -c "
import socket,sys
h,p=sys.argv[1].rsplit(':',1); s=socket.create_connection((h,int(p)),2); s.settimeout(1.5)
try: sys.exit(1 if s.recv(1)==b'' else 0)
except socket.timeout: sys.exit(0)" "$1" 2>/dev/null; }
probe(){ X=0 P=0; up $XBOX && X=1; up $PC && P=1; }  # once per launch: a dead node costs one 2 s timeout, not one per profile
args(){ # $1 profile -> fills A; returns 1 if its nodes are down
  [ -n "$X" ] || probe; N=()
  SPEC=(--spec-type draft-simple -md $M/qwen3-0.6b-q8.gguf --spec-draft-n-max 4 -ngld 0)
  case "$1" in
    fast) A=(-m $M/bonsai-8b-q1_0.gguf -c 4096) ;;
    q14)  [ $X = 1 ] || return 1; N=($XBOX); A=(-m $M/qwen3-14b-q4km.gguf -ngl 19 -c 4096 --rpc $XBOX "${SPEC[@]}") ;;
    big)  [ $X = 1 ] && [ $P = 1 ] || return 1; N=($XBOX $PC)
          A=(-m $M/qwen36-35b-a3b-iq3xxs.gguf -ngl 32 -ts 11,21 -ot "^output.weight=CPU" -c 16384 --rpc $XBOX,$PC) ;;  # output head on Bastion: logits stay local (+16%)
    *) return 2 ;;
  esac; echo "[cluster] $(date +%T) profile=$1 nodes: xbox=$X pc=$P"; }
# node_lost: llama-server's own TCP link to each profile worker. A stopped worker closes it at once; probing the
# worker with a second connection is not safe (it serves one client). Checked only after every link has been seen.
conns_ok(){ for n in "${N[@]}"; do ss -Htn state established "( dst $n )" | grep -q . || return 1; done; }
node_lost(){ if conns_ok; then SEEN=1; return 1; fi; [ "$SEEN" = 1 ]; }
# Silent drop (power/network loss) leaves the worker socket open and llama.cpp waits ~forever. The shim turns on TCP
# keepalive + TCP_USER_TIMEOUT (3 s) on llama-server's own RPC sockets: the kernel then closes a dead link, which
# node_lost sees and llama.cpp fails the request at once. Probes are answered by the worker's kernel, so a busy worker passes.
KA=~/xboxai-rpc/rpc_keepalive.so
run(){ cd $BIN && GGML_RPC=1 LD_PRELOAD=$KA exec ./llama-server "${A[@]}" -t 4 --host 127.0.0.1 --port $PORT --no-warmup; }
if [ "$1" != auto ]; then args "$1" || { echo "[cluster] $1 unavailable (nodes down or bad profile)"; exit 2; }; run; fi
while true; do
  probe; for p in big q14 fast; do args $p && break; done
  SEEN=0; echo "$p" > ~/cluster-state; ( run ) > $LOG 2>&1 & S=$!
  until node_lost || grep -qF -e "an RPC worker was lost" -e "decode() failed" $LOG 2>/dev/null || ! kill -0 $S 2>/dev/null; do sleep 1; done
  echo down > ~/cluster-state; echo "[cluster] $(date +%T.%3N) worker lost or server exited -> relaunching"; kill -9 $S 2>/dev/null; wait $S 2>/dev/null; sleep 1
done
