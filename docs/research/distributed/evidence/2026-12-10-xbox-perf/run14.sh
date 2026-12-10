#!/bin/bash
# distributed 14B (-ngl 19, gpu_weights_mb=3600): threadpool off (before) vs on (0.1.0.11 default), 3 reps x 128 tok
cd "$(dirname "$0")"
export NGL=19 XGPU_MB=3600
XCFG="cpu_threadpool=0" timeout 2400 python -u rpcperf.py qwen3-14b-q4km.gguf d3d12 14b-tp0 3 128
XCFG="cpu_threadpool=1" timeout 2400 python -u rpcperf.py qwen3-14b-q4km.gguf d3d12 14b-tp1 3 128
echo RUN14_DONE
