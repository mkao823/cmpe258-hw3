"""Tables + figures for the HW3 report, from run directories only."""
import json, math, re
from collections import defaultdict
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy.stats import binomtest
H = Path(__file__).resolve().parents[1]; R, F, O = H / "runs", H / "figs", H / "results"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#e34948"]
TASKS = [("arc_easy", "acc_norm", "ARC-Easy", .25), ("arc_challenge", "acc_norm", "ARC-Challenge", .25), ("hellaswag", "acc_norm", "HellaSwag", .25),
         ("mmlu", "acc", "MMLU", .25), ("gsm8k", "exact_match", "GSM8K (5-shot)", 0.)]
def samples(d):
    """{task: {question key: 0/1}} from lm_eval --log_samples files; MMLU pooled over subjects (micro average)."""
    out = defaultdict(dict)
    for f in Path(d).rglob("samples_*.jsonl"):
        t = re.match(r"samples_(.+?)_\d{4}-", f.name).group(1); g = "mmlu" if t.startswith("mmlu") else t
        m = next((x[1] for x in TASKS if x[0] == g), None)
        for l in open(f, encoding="utf-8"):
            r = json.loads(l)
            if g == "gsm8k" and r.get("filter") != "flexible-extract": continue
            out[g][(t, r["doc_id"])] = float(r[m])
    return out
def bpb(n):
    p = R / "bpb" / n / "metrics.json"; return json.loads(p.read_text())["val_bpb"] if p.exists() else float("nan")
base = {d.name: samples(d) for d in sorted((R / "bench_base").iterdir()) if d.is_dir()}
tuned = {d.name: samples(d) for d in sorted((R / "bench_tuned").iterdir()) if d.is_dir()} if (R / "bench_tuned").exists() else {}
order = [m for m in ["gpt2-124M", "SmolLM2-135M", "SmolLM2-360M", "Qwen2.5-0.5B", "Qwen3-0.6B-Base", "Qwen2.5-0.5B-Instruct"] if any(base.get(m, {}).values())]
rows = []
for m in order + list(tuned):
    s = (base | tuned)[m]; b = bpb(f"bpb_{m.replace('gpt2-124M', 'gpt2')}_s1337") if m in base else bpb("bpb_" + m)
    for t, _, lab, ch in TASKS:
        v = list(s[t].values())
        if v:
            p, n = np.mean(v), len(v); rows.append({"model": m, "task": lab, "n": n, "acc": p, "se": math.sqrt(p * (1 - p) / n), "chance": ch, "z_vs_chance": (p - ch) / math.sqrt(ch * (1 - ch) / n) if ch else None, "bpb": b})
df = pd.DataFrame(rows); df.to_csv(O / "benchmarks.csv", index=False)
print(df[df.model.isin(order)].round(4).to_string())
# fig 1
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), width_ratios=[1, 3.4])
for i, m in enumerate(order):
    v = df[df.model == m].bpb.iloc[0]; a.plot(v, len(order) - i, "o", ms=7, color=C[i]); a.annotate(f"{v:.3f}", (v, len(order) - i), xytext=(7, -3), textcoords="offset points", fontsize=8)
a.set_yticks(range(len(order), 0, -1), order); a.set_ylim(.4, len(order) + .6); a.set_xlim(.9, 1.13); a.set_xlabel("FineWeb bits per byte")
w = .8 / len(order)
for i, m in enumerate(order):
    d = df[df.model == m].set_index("task")
    for j, (_, _, lab, ch) in enumerate(TASKS):
        if lab in d.index: b.bar(j - .4 + w * (i + .5), d.acc[lab] * 100, w * .9, yerr=d.se[lab] * 100, color=C[i], error_kw={"lw": .8}, label=m if j == 0 else None)
for j, t in enumerate(TASKS): b.hlines(t[3] * 100, j - .45, j + .45, color="k", ls="--", lw=1, label="chance" if j == 0 else None)
b.set_xticks(range(len(TASKS)), [t[2] for t in TASKS]); b.set_ylabel("accuracy (%), ±1 SE"); b.legend(fontsize=7, ncol=2, frameon=False); b.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig(F / "fig1_benchmarks.png", dpi=170); plt.close(fig)
# tuned vs base, paired on identical questions
pr = []
for m, s in tuned.items():
    ref = base["SmolLM2-360M" if m.startswith("sft") else "Qwen2.5-0.5B-Instruct"]
    for t, _, lab, _ in TASKS:
        k = s[t].keys() & ref[t].keys()
        if k:
            up = sum(s[t][q] > ref[t][q] for q in k); dn = sum(s[t][q] < ref[t][q] for q in k)
            pr.append({"model": m, "setting": m[:-6], "task": lab, "n": len(k), "base": np.mean([ref[t][q] for q in k]), "tuned": np.mean([s[t][q] for q in k]),
                       "delta_pts": 100 * (up - dn) / len(k), "se_pts": 100 * math.sqrt(max(up + dn - (up - dn) ** 2 / len(k), 0)) / len(k), "gained": up, "lost": dn, "mcnemar_p": binomtest(up, up + dn).pvalue if up + dn else 1.})
if pr:
    P = pd.DataFrame(pr); P.to_csv(O / "alignment_tax.csv", index=False); print(P.round(4).to_string())
    sets = list(dict.fromkeys(P.setting)); fig, axs = plt.subplots(1, 2, figsize=(10, 3.1), sharey=True)
    for ax, kind, ttl in zip(axs, ("sft", "dpo"), ("SFT minus SmolLM2-360M", "DPO minus Qwen2.5-0.5B-Instruct")):
        ss = sorted([x for x in sets if x.startswith(kind)], key=lambda x: float(re.sub(r".*_[nb]", "", x)))
        for i, st in enumerate(ss):
            for j, t in enumerate(TASKS):
                d = P[(P.setting == st) & (P.task == t[2])]
                for q, (_, r) in enumerate(d.iterrows()): ax.errorbar(j + (i - 1) * .24 + (q - .5) * .08, r.delta_pts, yerr=1.96 * r.se_pts, fmt="o", ms=3.5, lw=1, color=C[i], label=st if j == q == 0 else None)
        ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(len(TASKS)), [t[2].replace(" (5-shot)", "") for t in TASKS]); ax.set_title(ttl, fontsize=9); ax.legend(fontsize=7, frameon=False)
    axs[0].set_ylabel("accuracy change (points)\n95% paired CI, one dot per seed"); fig.tight_layout(); fig.savefig(F / "fig4_alignment_tax.png", dpi=170); plt.close(fig)
# finetuning curves
runs = [(json.loads(p.read_text()), p.parent) for p in sorted((R / "ft").glob("*/metrics.json"))]
def curves(prefix, key, b0):
    g = defaultdict(list)
    for m, d in runs:
        if m["name"].startswith(prefix):
            e = [json.loads(l) for l in open(d / "eval_log.jsonl")]; g[m["name"]].append(([0] + [x["step"] for x in e], [m[f"before_{b0}"]] + [x[key] for x in e]))
    return dict(sorted(g.items(), key=lambda kv: float(re.sub(r".*_[nb]", "", kv[0]))))
def draw(ax, g, scale=lambda n: 1.):
    for i, (n, cs) in enumerate(g.items()):
        y = np.array([c[1] for c in cs]) * scale(n); ax.plot(cs[0][0], y.mean(0), "o-", ms=3, color=C[i], label=n); ax.fill_between(cs[0][0], y.min(0), y.max(0), color=C[i], alpha=.2)
    ax.set_xlabel("optimizer step"); ax.legend(fontsize=7, frameon=False)
g = curves("sft", "val_response_nll", "val_response_nll")
if g:
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3)); draw(a, g); a.set_ylabel("held-out answer loss (nats/token)\nmean, band = seed range")
    for i, n in enumerate(g):
        L = [[json.loads(l) for l in open(d / "train_log.jsonl")] for m, d in runs if m["name"] == n]; b.plot([x["step"] for x in L[0]], np.mean([[x["loss"] for x in l] for l in L], 0), color=C[i], label=n)
    b.set_xlabel("optimizer step"); b.set_ylabel("training loss (nats/token)"); b.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(F / "fig2_sft.png", dpi=170); plt.close(fig)
g = curves("dpo", "val_reward_acc", "val_reward_acc")
if g:
    fig, ax = plt.subplots(1, 3, figsize=(11, 3)); draw(ax[0], g); ax[0].axhline(.5, color="k", ls="--", lw=.8); ax[0].set_ylabel("held-out reward accuracy")
    mg = curves("dpo", "val_reward_margin", "val_reward_margin"); draw(ax[1], mg); ax[1].set_ylabel("reward margin (includes β)")
    draw(ax[2], mg, lambda n: 1 / float(n.split("_b")[1])); ax[2].set_ylabel("margin / β (nats)"); fig.tight_layout(); fig.savefig(F / "fig3_dpo.png", dpi=170); plt.close(fig)
if runs:
    M = pd.DataFrame([m for m, _ in runs]); M.to_csv(O / "finetune_runs.csv", index=False)
    print(M[[c for c in M if c.startswith(("name", "seed", "before", "after", "train_time", "n_"))]].round(4).to_string())
