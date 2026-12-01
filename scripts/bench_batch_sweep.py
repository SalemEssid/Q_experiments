"""Batch-size sweep in vLLM: up to how many tokens per step is W4A16 faster than BF16?

W4A16 reads 4x fewer weight bytes but still computes in BF16 (the weights are unpacked on chip). It can only be
faster while a step is limited by reading the weights, i.e. while a step processes few tokens. On the A40
(110 TFLOPS BF16, 696 GB/s) a BF16 linear layer stops being memory-bound at about 160 tokens per step, a W4A16
layer at about 40. This script measures where that happens for the whole model, with the settings of bench_vllm.py:
  decode:  B concurrent requests (64-token prompts) each generating 129 tokens. Decode step time =
           (T(129 tokens) - T(1 token)) / 128, decode speed = B / step time, for B = 1, 2, 4, ..., 256
  prefill: one request of L prompt tokens -> 1 token. Prefill speed = L / time to first token, L = 16 ... 2040
Usage (from ~/Q_experiments, vllm venv active):
  python scripts/bench_batch_sweep.py --model models/Llama-3.2-1B-RTN-W4A16_ASYM
  python scripts/bench_batch_sweep.py --summary     (tables comparing every model in results/speed_sweep)
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # same setting as bench_vllm.py

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
PREFILL_LENGTHS = [16, 32, 64, 128, 256, 512, 1024, 2040]  # 2040 + 1 output token fits max_model_len 2048
DECODE_PROMPT, DECODE_TOKENS = 64, 129
OUT_DIR = Path("results/speed_sweep")


def run(model):
    import torch
    import vllm
    from vllm import LLM

    from bench_vllm import GPU_MEMORY_UTILIZATION, MAX_MODEL_LEN, gpu_tflops, median_time, random_prompts

    tflops_before = gpu_tflops()
    llm = LLM(model=model, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
              enable_prefix_caching=False, seed=0)

    decode = []
    for b in BATCHES:
        prompts = random_prompts(b, DECODE_PROMPT, seed=10 + b)
        t_first, _ = median_time(llm, prompts, max_tokens=1, warmup=1, repeats=3)
        t_all, _ = median_time(llm, prompts, max_tokens=DECODE_TOKENS, warmup=1, repeats=3)
        step = (t_all - t_first) / (DECODE_TOKENS - 1)
        decode.append({"batch": b, "step_ms": round(step * 1e3, 3), "decode_tokens_per_s": round(b / step, 1)})
        print(f"decode  batch {b:4d}: step {step * 1e3:7.2f} ms = {b / step:9.1f} tok/s", flush=True)

    prefill = []
    for length in PREFILL_LENGTHS:
        prompts = random_prompts(1, length, seed=100 + length)
        t, _ = median_time(llm, prompts, max_tokens=1, warmup=2, repeats=5)
        prefill.append({"prompt_tokens": length, "ttft_ms": round(t * 1e3, 2), "prefill_tokens_per_s": round(length / t)})
        print(f"prefill {length:4d} tokens: {t * 1e3:7.2f} ms = {length / t:9.0f} tok/s", flush=True)

    result = {
        "model": model,
        "decode": decode,
        "prefill": prefill,
        "settings": {"decode_prompt_tokens": DECODE_PROMPT, "decode_tokens": DECODE_TOKENS,
                     "max_model_len": MAX_MODEL_LEN, "gpu_memory_utilization": GPU_MEMORY_UTILIZATION,
                     "prefix_caching": False},
        "gpu_tflops_before": tflops_before,
        "gpu_tflops_after": gpu_tflops(),
        "vllm": vllm.__version__,
        "torch": torch.__version__,
    }
    out = OUT_DIR / f"{Path(model).name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print("Saved to", out)


def summary():
    """Speed of every format relative to BF16 of the same size, per batch size and per prompt length."""
    results = {}
    for f in sorted(OUT_DIR.glob("*.json")):
        r = json.loads(f.read_text())
        name = Path(r["model"]).name
        size = "1B" if "-1B" in name else "3B"
        fmt = "BF16" if "W4A16" not in name and "W8A8" not in name else ("W4A16" if "W4A16" in name else "W8A8")
        results.setdefault(size, {})[fmt] = r
    for size, by_fmt in results.items():
        if "BF16" not in by_fmt:
            continue
        others = [f for f in ("W4A16", "W8A8") if f in by_fmt]
        print(f"\n=== Llama-3.2-{size}: decode speed (tok/s) vs concurrent requests, speedup vs BF16 in brackets")
        print("batch  " + "  ".join(f"{f:>18s}" for f in ["BF16"] + others))
        for i, row in enumerate(by_fmt["BF16"]["decode"]):
            base = row["decode_tokens_per_s"]
            cells = [f"{base:18.1f}"]
            for f in others:
                v = by_fmt[f]["decode"][i]["decode_tokens_per_s"]
                cells.append(f"{v:10.1f} ({v / base:4.2f}x)")
            print(f"{row['batch']:5d}  " + "  ".join(cells))
        print(f"=== Llama-3.2-{size}: prefill speed (tok/s) vs prompt length, one request")
        print("tokens " + "  ".join(f"{f:>18s}" for f in ["BF16"] + others))
        for i, row in enumerate(by_fmt["BF16"]["prefill"]):
            base = row["prefill_tokens_per_s"]
            cells = [f"{base:18d}"]
            for f in others:
                v = by_fmt[f]["prefill"][i]["prefill_tokens_per_s"]
                cells.append(f"{v:10d} ({v / base:4.2f}x)")
            print(f"{row['prompt_tokens']:5d}  " + "  ".join(cells))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        summary()
    elif args.model:
        run(args.model)
    else:
        parser.error("--model or --summary")


# vLLM starts helper processes; this guard stops them from re-running the script.
if __name__ == "__main__":
    main()
