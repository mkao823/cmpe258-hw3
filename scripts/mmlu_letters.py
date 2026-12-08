"""MMLU: which letter each model picks (explains scores below 25%), and the score an always-one-letter guesser would get."""
import json, glob, collections
from pathlib import Path
H = Path(__file__).resolve().parents[1]; out = {}
for d in sorted((H / "runs/bench_base").iterdir()):
    pk, gold, ok = collections.Counter(), collections.Counter(), 0
    for f in d.rglob("samples_mmlu_*.jsonl"):
        for l in open(f, encoding="utf8"):
            r = json.loads(l); ll = [float(x[0]) if not isinstance(x[0], list) else float(x[0][0]) for x in r["filtered_resps"]]
            p = ll.index(max(ll)); g = int(r["target"]); pk[p] += 1; gold[g] += 1; ok += p == g
    n = sum(pk.values())
    if n: out[d.name] = {"n": n, "acc": ok / n, "picks_ABCD": [round(pk[i] / n, 3) for i in range(4)], "gold_ABCD": [round(gold[i] / n, 3) for i in range(4)]}; print(d.name, out[d.name])
(H / "results/mmlu_letters.json").write_text(json.dumps(out, indent=1))
