#!/bin/bash
# baseline matrix: 4 models x CPU (0) / GPU (99), 3 reps, 128 tokens
cd "$(dirname "$0")"
for m in lfm25-350m lfm25-1.2b-instruct qwen3-4b-instruct-2507 lfm25-8b-a1b; do
  for gl in 0 99; do timeout 1200 python -u perfx.py $m $gl base-g$gl 3 128 || echo "FAIL $m $gl"; done
done
python -u perfx.py lfm25-350m default restore 0 4 >/dev/null 2>&1
echo MATRIX_DONE
