#!/bin/bash
# RPC matrix, all layers on the Xbox (-ngl 99): CPU worker, GPU worker with per-call CPU threads (pre-0.1.0.11
# behaviour, cpu_threadpool=0), GPU worker with the persistent threadpool (0.1.0.11+ default). 3 reps x 128 tok.
cd "$(dirname "$0")"
for m in LFM2.5-350M-QAD-Q4_0.gguf LFM2.5-1.2B-Instruct-QAD-Q4_0.gguf spark-x26-4b-q4km.gguf; do
  XCFG="cpu_threadpool=1" timeout 1800 python -u rpcperf.py $m cpu base 3 128 || echo "FAIL $m cpu"
  XCFG="cpu_threadpool=0" timeout 1800 python -u rpcperf.py $m d3d12 tp0 3 128 || echo "FAIL $m tp0"
  XCFG="cpu_threadpool=1" timeout 1800 python -u rpcperf.py $m d3d12 tp1 3 128 || echo "FAIL $m tp1"
done
timeout 1200 python -u perfx.py spark-x26-4b 99 base-g99 3 128 || echo "FAIL spark native g99"
timeout 1200 python -u perfx.py spark-x26-4b 0 base-g0 3 128 || echo "FAIL spark native g0"
echo RPC_DONE
