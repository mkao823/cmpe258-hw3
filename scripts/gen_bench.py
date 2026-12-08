"""Write configs/bench_base.yaml and bench_tuned.yaml: part3/B2_laptop.yaml + our models, with larger limits.
MMLU is its own group because its long prompts x 151k-token vocabulary need a small batch (GPU memory)."""
from pathlib import Path
import copy, yaml
H = Path(__file__).resolve().parents[1]
G = {"cloze": {"tasks": ["arc_easy", "arc_challenge", "hellaswag"], "num_fewshot": 0, "limit": 1000, "batch_size": 16},
     "mmlu": {"tasks": ["mmlu"], "num_fewshot": 0, "limit": 1000, "batch_size": 4},
     "math": {"tasks": ["gsm8k"], "num_fewshot": 5, "limit": 200, "batch_size": 16}}
GT = copy.deepcopy(G); GT["mmlu"]["limit"] = 100      # first 100 per subject: a subset of the base run's questions, so still paired
S, Q = "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen2.5-0.5B-Instruct"
base = [("Qwen2.5-0.5B-Instruct", Q), ("SmolLM2-135M", "HuggingFaceTB/SmolLM2-135M"), ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B"),
        ("gpt2-124M", "gpt2"), ("Qwen3-0.6B-Base", "Qwen/Qwen3-0.6B-Base"), ("SmolLM2-360M", S)]
tuned = [m for s in (1337, 1338) for m in [(f"sft_n{n}_s{s}", S) for n in (500, 2000, 8000)] + [(f"dpo_b{b}_s{s}", Q) for b in (0.05, 0.1, 0.5)]]
def dump(name, ms, g, fname=None):
    cfg = {"name": name, "out_dir": (H / "runs").as_posix(), "device": "cuda", "models": ms, "task_groups": g}
    (H / "configs" / f"{fname or name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
# SmolLM2-360M cloze+mmlu were already run as one group ("knowledge", same limits, batch 8)
dump("bench_base", [{"name": n, "hf": h, "dtype": "float32", **({"skip_groups": ["cloze", "mmlu"]} if n == "SmolLM2-360M" else {"skip_groups": ["mmlu", "math"]} if n == "Qwen3-0.6B-Base" else {})} for n, h in base], G)
dump("bench_tuned", [{"name": n, "hf": h, "dtype": "float32", "peft": (H / "runs/ft" / n / "adapter").as_posix()} for n, h in tuned], GT)
# Qwen3-0.6B-Base: 8 KV heads x fp32 x run-on answers up to 2,048 tokens needs ~22 GB of cache at batch 16, so GSM8K runs at batch 4
Q3 = copy.deepcopy(G); Q3.pop("cloze"); Q3["math"]["batch_size"] = 4
dump("bench_base", [{"name": "Qwen3-0.6B-Base", "hf": "Qwen/Qwen3-0.6B-Base", "dtype": "float32"}], {"math": Q3["math"], "mmlu": Q3["mmlu"]}, "bench_base_qwen3")
# Priority order for the deadline (same out_dir as bench_tuned, finished jobs are skipped). SFT MMLU uses batch 8, like untuned SmolLM2-360M.
TM = [{"name": n, "hf": h, "dtype": "float32", "peft": (H / "runs/ft" / n / "adapter").as_posix()} for n, h in tuned]
GS = copy.deepcopy(GT); GS["mmlu"]["batch_size"] = 8
sft = [m for m in TM if m["name"].startswith("sft")]; dpo = [m for m in TM if m["name"].startswith("dpo")]
dump("bench_tuned", [m for m in sft if m["name"].endswith("1338")], GS, "bench_tuned_sft_1338")
dump("bench_tuned", sft, GS, "bench_tuned_sft")
dump("bench_tuned", dpo, {"cloze": GT["cloze"]}, "bench_tuned_dpo_cloze")
dump("bench_base", [{"name": "Qwen3-0.6B-Base", "hf": "Qwen/Qwen3-0.6B-Base", "dtype": "float32"}], {"mmlu": Q3["mmlu"]}, "bench_base_qwen3_mmlu")
