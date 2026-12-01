#!/usr/bin/env bash
# Profile the prefill workload of bench_vllm.py (32 x 1024 tokens -> 1 token) for one checkpoint per format, 1B and 3B:
#   BF16, W4A16 (RTN; GPTQ and AWQ run the same Marlin kernel) and W8A8 (RTN; SmoothQuant runs the same CUTLASS kernel).
# It first checks that GPU kernels can be traced on this vGPU, and stops if not.
# Options (environment variables):
#   WORKLOAD=throughput  profile the throughput workload instead (256 requests x 512 -> 256 tokens)
#   MNBT=32768           the whole prefill in one vLLM step instead of 4 steps of 8192 tokens
# Runs whose summary exists are skipped. Run from ~/Q_experiments, vllm venv active, in tmux (about 15 min):
#   bash scripts/run_profile_prefill.sh
set -e -o pipefail
python scripts/profile_prefill.py --check
mkdir -p logs
workload=${WORKLOAD:-prefill}
extra=(--workload "$workload")
suffix=""
[ "$workload" = prefill ] || suffix="_$workload"
if [ -n "${MNBT:-}" ]; then extra+=(--max-num-batched-tokens "$MNBT"); suffix="${suffix}_mnbt$MNBT"; fi
for size in 1B 3B; do
  for model in meta-llama/Llama-3.2-$size models/Llama-3.2-$size-RTN-W4A16_ASYM models/Llama-3.2-$size-RTN-W8A8; do
    name=$(basename "$model")$suffix
    if [ -e "results/profile/$name.json" ]; then echo "skip $name (done)"; continue; fi
    python scripts/profile_prefill.py --model "$model" "${extra[@]}" 2>&1 | tee "logs/profile_$name.log" \
      | sed -n '/^=== /,/^Saved to/p'
  done
done
