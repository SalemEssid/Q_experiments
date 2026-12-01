"""Profile a vLLM workload of bench_vllm.py with the PyTorch profiler and split the GPU time by kernel type.

bench_vllm.py only measures end-to-end speed. This script runs one of its workloads with the same prompts and
settings:
  --workload prefill     (default) 32 requests x 1024 random tokens -> 1 token
  --workload throughput  256 requests x 512 tokens -> 256 new tokens (prefill and decode steps mixed)
It records every GPU kernel (torch profiler, through CUPTI) and reports:
  - how much of the wall time the GPU is busy (idle gaps = CPU, scheduling or kernel-launch overhead)
  - GPU time per kernel type: GEMMs (BF16 cuBLAS, Marlin W4A16, CUTLASS INT8), attention, activation quantization,
    fused element-wise kernels (norms, SiLU, RoPE, residual adds), copies, other
  - the arithmetic rate of the GEMMs and of attention (TFLOPS; TOPS for INT8), from the model's exact FLOP count
  - the top kernels by GPU time (to check the categories)
Step 0, a few seconds: check that kernel tracing works on this vGPU (NVIDIA vGPUs can have profiling disabled):
  python scripts/profile_prefill.py --check
Usage (from ~/Q_experiments, vllm venv active):
  python scripts/profile_prefill.py --model meta-llama/Llama-3.2-1B [--workload throughput]
Traces: outputs/profile/<name>/ (open the .pt.trace.json.gz in https://ui.perfetto.dev). Summary: results/profile/<name>.json
"""
import argparse
import glob
import gzip
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")  # same setting as bench_vllm.py

import torch

# The workloads of bench_vllm.py (same sizes and prompt seeds)
WORKLOADS = {
    "prefill": {"requests": 32, "prompt_tokens": 1024, "max_tokens": 1, "seed": 1},
    "throughput": {"requests": 256, "prompt_tokens": 512, "max_tokens": 256, "seed": 2},
}

# The first matching pattern wins (case-insensitive), so the order matters: the INT8 activation-quantization
# kernel also has "int8" in its name, and FlashAttention's kernel names contain "cutlass", so both are tested
# before the GEMMs.
CATEGORIES = [
    ("activation quantization", r"int8_quant|quant_kernel|quantize"),
    ("attention", r"flash|fmha|attn|attention|paged"),
    ("GEMM INT8 (CUTLASS)", r"signed char|int8|imma|i8i8|s8s8|scaled_mm"),
    ("GEMM W4A16 (Marlin)", r"marlin"),
    ("GEMM BF16 (cuBLAS/CUTLASS)", r"gemm|cublas|xmma|s16816|nvjet|cutlass"),
    ("norm/SiLU/RoPE/adds (fused)", r"triton|rms|norm|silu|act_and_mul|rotary|rope|elementwise|reduce|copy|cat"),
]
GEMMS = {"GEMM INT8 (CUTLASS)", "GEMM W4A16 (Marlin)", "GEMM BF16 (cuBLAS/CUTLASS)"}


def categorize(name, cat):
    if cat != "kernel":
        return "memcpy/memset"
    for label, pattern in CATEGORIES:
        if re.search(pattern, name, re.IGNORECASE):
            return label
    return "other"


def gpu_events(trace_path):
    """GPU kernels, copies and memsets from a Chrome trace written by the torch profiler (times in microseconds)."""
    opener = gzip.open if str(trace_path).endswith(".gz") else open
    with opener(trace_path, "rt") as f:
        trace = json.load(f)
    return [e for e in trace.get("traceEvents", [])
            if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]


def busy_time(events):
    """Union of the GPU intervals (us), so kernels that overlap are not counted twice."""
    total, cur_start, cur_end = 0.0, None, None
    for start, dur in sorted((e["ts"], e["dur"]) for e in events):
        end = start + dur
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start
    return total


def workload_flops(cfg, requests, prompt_tokens, max_tokens, **_):
    """FLOPs of a workload: linear layers, lm_head (one row per generated token) and attention.
    Each request: one prefill of prompt_tokens, then max_tokens - 1 decode steps of one token."""
    cfg = getattr(cfg, "text_config", None) or cfg
    d, n_layers, ff = cfg.hidden_size, cfg.num_hidden_layers, cfg.intermediate_size
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", None) or d // nh
    per_layer = d * nh * hd + 2 * d * nkv * hd + nh * hd * d + 3 * d * ff  # q, k, v, o, gate, up, down
    p, steps = prompt_tokens, max_tokens - 1
    tokens = requests * (p + steps)
    # attention pairs: prefill token t attends to t tokens; decode step j attends to p + j tokens
    pairs = requests * (p * (p + 1) / 2 + steps * p + steps * (steps + 1) / 2)
    return {
        "linear": 2 * per_layer * n_layers * tokens,
        "lm_head": 2 * cfg.vocab_size * d * requests * max_tokens,
        "attention": 4 * nh * hd * n_layers * pairs,  # Q K^T and P V
    }


def check():
    """Does CUPTI kernel tracing work here? NVIDIA vGPUs can have profiling disabled by the host."""
    from torch.profiler import ProfilerActivity, profile

    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ a
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(10):
            a @ a
        torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "check.json")
        prof.export_chrome_trace(path)
        kernels = [e for e in gpu_events(path) if e["cat"] == "kernel"]
    if not kernels:
        sys.exit("FAILED: no GPU kernels were recorded. Kernel tracing (CUPTI) is probably disabled on this vGPU; "
                 "on NVIDIA vGPU the host administrator has to enable profiling for the VM.")
    mean_us = sum(k["dur"] for k in kernels) / len(kernels)
    print(f"OK: {len(kernels)} GPU kernels recorded (expected 10), mean {mean_us:.0f} us, "
          f"e.g. {kernels[0]['name'][:80]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="only test that GPU kernels can be traced")
    parser.add_argument("--model")
    parser.add_argument("--workload", choices=sorted(WORKLOADS), default="prefill")
    parser.add_argument("--max-num-batched-tokens", type=int, default=None,
                        help="tokens per vLLM step (default: vLLM's own, 8192 in our benchmark runs)")
    parser.add_argument("--repeats", type=int, default=3, help="unprofiled timing runs")
    parser.add_argument("--out-dir", default="results/profile")
    args = parser.parse_args()
    if args.check:
        check()
        return
    if not args.model:
        parser.error("--model is required (or --check)")

    import vllm
    from vllm import LLM, SamplingParams

    from bench_vllm import GPU_MEMORY_UTILIZATION, MAX_MODEL_LEN, gpu_tflops, random_prompts

    w = WORKLOADS[args.workload]
    name = Path(args.model).name + ("" if args.workload == "prefill" else f"_{args.workload}")
    name += f"_mnbt{args.max_num_batched_tokens}" if args.max_num_batched_tokens else ""
    trace_dir = (Path("outputs/profile") / name).resolve()  # vLLM needs an absolute path
    shutil.rmtree(trace_dir, ignore_errors=True)
    trace_dir.mkdir(parents=True)

    tflops_before = gpu_tflops()
    extra = {"max_num_batched_tokens": args.max_num_batched_tokens} if args.max_num_batched_tokens else {}
    llm = LLM(
        model=args.model,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        enable_prefix_caching=False,
        seed=0,
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(trace_dir),
            "torch_profiler_with_stack": False,  # stacks add CPU overhead to every op
            "torch_profiler_record_shapes": False,
            "torch_profiler_use_gzip": True,
            "torch_profiler_dump_cuda_time_total": True,  # also writes a per-kernel table (*.profiler_out.txt)
        },
        **extra,
    )
    model_config = llm.llm_engine.vllm_config.model_config
    hf_config = getattr(model_config, "hf_text_config", None) or model_config.hf_config
    step_tokens = llm.llm_engine.vllm_config.scheduler_config.max_num_batched_tokens

    prompts = random_prompts(w["requests"], w["prompt_tokens"], seed=w["seed"])  # the same prompts as bench_vllm.py
    params = SamplingParams(max_tokens=w["max_tokens"], temperature=0, ignore_eos=True)
    llm.generate(prompts, params, use_tqdm=False)  # warm-up (compilation, caches), as in bench_vllm.py
    runs = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        llm.generate(prompts, params, use_tqdm=False)
        runs.append(time.perf_counter() - start)
    wall = statistics.median(runs)

    llm.start_profile()
    start = time.perf_counter()
    llm.generate(prompts, params, use_tqdm=False)
    wall_profiled = time.perf_counter() - start
    llm.stop_profile()
    tflops_after = gpu_tflops()

    trace = None
    for _ in range(60):  # the worker writes the trace when profiling stops
        files = sorted(glob.glob(str(trace_dir / "*.pt.trace.json*")), key=os.path.getmtime)
        if files:
            trace = files[-1]
            break
        time.sleep(1)
    if trace is None:
        sys.exit(f"no trace file in {trace_dir}")
    events = gpu_events(trace)
    if not events:
        sys.exit("the trace has no GPU kernels: kernel tracing does not work here (run --check)")

    window_s = (max(e["ts"] + e["dur"] for e in events) - min(e["ts"] for e in events)) / 1e6
    busy_s = busy_time(events) / 1e6
    by_type, by_kernel = {}, {}
    for e in events:
        label = categorize(e["name"], e["cat"])
        by_type[label] = by_type.get(label, 0.0) + e["dur"] / 1e6
        k = by_kernel.setdefault(e["name"], {"type": label, "count": 0, "seconds": 0.0})
        k["count"] += 1
        k["seconds"] += e["dur"] / 1e6
    kernel_total = sum(by_type.values())

    flops = workload_flops(hf_config, **w)
    gemm_s = sum(v for k, v in by_type.items() if k in GEMMS)
    attn_s = by_type.get("attention", 0.0)
    # what bench_vllm.py reports: prompt tokens/s for prefill, output tokens/s for throughput
    tokens = w["requests"] * (w["prompt_tokens"] if args.workload == "prefill" else w["max_tokens"])
    rates = {
        "gemm_tflops": round((flops["linear"] + flops["lm_head"]) / gemm_s / 1e12, 1) if gemm_s else None,
        "attention_tflops": round(flops["attention"] / attn_s / 1e12, 1) if attn_s else None,
        "model_tflops_over_wall": round(sum(flops.values()) / wall / 1e12, 1),
    }
    top = sorted(by_kernel.items(), key=lambda kv: -kv[1]["seconds"])[:25]

    result = {
        "model": args.model,
        "workload": {"name": args.workload, **w},
        "max_num_batched_tokens": step_tokens,
        "wall_s": round(wall, 4),
        "wall_runs_s": [round(t, 4) for t in runs],
        "tokens_per_s": round(tokens / wall),
        "tokens_per_s_means": "prompt tokens/s" if args.workload == "prefill" else "output tokens/s",
        "wall_profiled_s": round(wall_profiled, 4),
        "gpu_busy_s": round(busy_s, 4),
        "gpu_window_s": round(window_s, 4),
        "gpu_seconds_by_type": {k: round(v, 5) for k, v in sorted(by_type.items(), key=lambda kv: -kv[1])},
        "flops": flops,
        **rates,
        "top_kernels": [{"name": n[:200], **{k: (round(v, 5) if k == "seconds" else v) for k, v in s.items()}}
                        for n, s in top],
        "gpu_tflops_before": tflops_before,
        "gpu_tflops_after": tflops_after,
        "trace": trace,
        "vllm": vllm.__version__,
        "torch": torch.__version__,
    }
    out = Path(args.out_dir) / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))

    unit = "prompt tok/s" if args.workload == "prefill" else "output tok/s"
    print(f"=== {name}: {args.workload}, {w['requests']} requests x {w['prompt_tokens']} -> {w['max_tokens']} tokens, "
          f"{step_tokens} tokens per step")
    print(f"wall time   {wall * 1e3:7.1f} ms unprofiled (median of {args.repeats}) = {tokens / wall:,.0f} {unit}; "
          f"profiled run {wall_profiled * 1e3:.1f} ms")
    print(f"GPU busy    {busy_s * 1e3:7.1f} ms = {busy_s / wall_profiled:.0%} of the profiled run "
          f"(first to last kernel {window_s * 1e3:.1f} ms)")
    print(f"model FLOPs {sum(flops.values()) / 1e12:.1f} T -> {rates['model_tflops_over_wall']} TFLOPS over the wall "
          f"time | BF16 matmul probe {tflops_before} / {tflops_after} TFLOPS")
    print("GPU time by kernel type:")
    for label, sec in sorted(by_type.items(), key=lambda kv: -kv[1]):
        note = ""
        if label in GEMMS and gemm_s:
            note = f"   all GEMMs together: {rates['gemm_tflops']} {'TOPS' if 'INT8' in label else 'TFLOPS'}"
        elif label == "attention" and attn_s:
            note = f"   {rates['attention_tflops']} TFLOPS"
        print(f"  {label:<28s} {sec * 1e3:8.1f} ms {100 * sec / kernel_total:5.1f}%{note}")
    print("top kernels (count, total ms, mean us, type, name):")
    for kname, s in top[:12]:
        print(f"  {s['count']:5d} {s['seconds'] * 1e3:8.1f} {s['seconds'] / s['count'] * 1e6:8.1f}  "
              f"{s['type'][:12]:<12s} {kname[:90]}")
    print("Saved to", out)


# vLLM starts helper processes; this guard stops them from re-running the script.
if __name__ == "__main__":
    main()
