#!/bin/bash
cd "$(dirname "$0")"
m=spark-x26-4b-q4km.gguf
XCFG="cpu_threadpool=0" timeout 1800 python -u rpcperf.py $m d3d12 tp0 3 128 || echo "FAIL tp0"
XCFG="cpu_threadpool=1" timeout 1800 python -u rpcperf.py $m d3d12 tp1 3 128 || echo "FAIL tp1"
timeout 1200 python -u perfx.py spark-x26-4b 99 base-g99 3 128 || echo "FAIL native g99"
timeout 1200 python -u perfx.py spark-x26-4b 0 base-g0 3 128 || echo "FAIL native g0"
echo RUN4B_DONE
