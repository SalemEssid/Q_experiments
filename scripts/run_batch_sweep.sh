#!/usr/bin/env bash
# Batch-size and prompt-length sweep (bench_batch_sweep.py) for BF16, W4A16 (RTN; GPTQ/AWQ use the same kernel)
# and W8A8 (RTN; SmoothQuant uses the same kernel), 1B and 3B. Shows up to how many tokens per step W4A16 is faster
# than BF16, and from where W8A8 is. Runs whose result exists are skipped; a comparison table is printed at the end.
# Run from ~/Q_experiments, vllm venv active, nothing else on the GPU, in tmux (about 25 min):
#   bash scripts/run_batch_sweep.sh
set -e -o pipefail
mkdir -p logs
for size in 1B 3B; do
  for model in meta-llama/Llama-3.2-$size models/Llama-3.2-$size-RTN-W4A16_ASYM models/Llama-3.2-$size-RTN-W8A8; do
    name=$(basename "$model")
    if [ -e "results/speed_sweep/$name.json" ]; then echo "skip $name (done)"; continue; fi
    echo "=== $name"
    python scripts/bench_batch_sweep.py --model "$model" 2>&1 | tee "logs/sweep_$name.log" | grep -E "^(decode|prefill) |Error"
  done
done
python scripts/bench_batch_sweep.py --summary
