"""Run the finetune / bpb queue, N at a time; finished runs (metrics.json) are skipped. usage: queue_ft.py ft|bpb|bpb_tuned N"""
import subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
H = Path(__file__).resolve().parents[1]
C = H / "configs"
jobs = []
if sys.argv[1] == "ft":
    for s in (1337, 1338):
        jobs += [(f"sft_n{n}", s, "sft_size", [f"data.n_train={n}"]) for n in (500, 2000, 8000)]
        jobs += [(f"dpo_b{b}", s, "dpo_beta", [f"train.dpo_beta={b}"]) for b in (0.05, 0.1, 0.5)]
elif sys.argv[1] == "bpb":
    for m in ("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB/SmolLM2-360M", "Qwen/Qwen2.5-0.5B", "gpt2", "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen2.5-0.5B-Instruct"):
        jobs.append((f"bpb_{m.split('/')[-1]}", 1337, "eval_bpb", [f"model.name={m}"]))
else:   # tuned models: from_pretrained(adapter dir) loads base + LoRA; needs a tokenizer beside the adapter
    from transformers import AutoTokenizer
    for a in sorted((H / "runs/ft").glob("*/adapter")):
        AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M" if a.parent.name.startswith("sft") else "Qwen/Qwen2.5-0.5B-Instruct").save_pretrained(a)
        jobs.append((f"bpb_{a.parent.name[:-6]}", int(a.parent.name[-4:]), "eval_bpb", [f"model.name={a.as_posix()}"]))
sub = "ft" if sys.argv[1] == "ft" else "bpb"
def go(job):
    name, seed, cfg, ov = job
    rd = H / "runs" / sub / f"{name}_s{seed}"
    if (rd / "metrics.json").exists():
        return
    time.sleep(12 * (jobs.index(job) % int(sys.argv[2])))   # stagger model loading (commit-memory peak)
    t = time.time()
    with open(H / "logs" / f"{name}_s{seed}.log", "w") as log:
        rc = subprocess.run([sys.executable, "-m", "nanolm.finetune", "-c", str(C / f"{cfg}.yaml"), f"name={name}", f"seed={seed}",
                             f"run_dir={rd.as_posix()}", *ov], stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{'ok  ' if rc == 0 else 'FAIL'} {name} s{seed} {(time.time() - t) / 60:.1f} min", flush=True)
with ThreadPoolExecutor(int(sys.argv[2])) as ex:
    list(ex.map(go, jobs))
