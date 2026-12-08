"""HW3 task 2: nanolm's mc_accuracy with the normalizer as a parameter (chars vs tokens), per-question output,
then question-by-question agreement with lm_eval's logged samples. usage: scoring.py [lm_eval samples_arc_easy*.jsonl]"""
import json, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from nanolm.benchmarks import arc_items
H = Path(__file__).resolve().parents[1]
NAME = "HuggingFaceTB/SmolLM2-360M"
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to("cuda").eval()
rows = []
for q, it in enumerate(arc_items()):
    s, nc, nt = [], [], []
    for ch in it["choices"]:                                   # same tokenization and scoring as mc_accuracy
        full = tok(it["context"] + ch, add_special_tokens=False)["input_ids"]
        n_ctx = len(tok(it["context"], add_special_tokens=False)["input_ids"])
        ids = torch.tensor([full], device="cuda")
        with torch.no_grad():
            lp = model(ids).logits.float().log_softmax(-1)[0, n_ctx - 1:-1]
        s.append(lp.gather(-1, ids[0, n_ctx:, None]).sum().item())
        nc.append(len(ch.lstrip(" "))); nt.append(len(full) - n_ctx)
    am = lambda v: max(range(len(v)), key=v.__getitem__)
    rows.append({"q": q, "context": it["context"], "choices": it["choices"], "label": it["label"], "ll": s, "chars": nc, "toks": nt,
                 "raw": am(s), "char": am([a / b for a, b in zip(s, nc)]), "tok": am([a / b for a, b in zip(s, nt)])})
(H / "results/scoring_rows.json").write_text(json.dumps(rows))
for n in (300, len(rows)):
    R = rows[:n]; acc = lambda k: sum(r[k] == r["label"] for r in R) / n
    F = [r for r in R if r["char"] != r["tok"]]
    print(f"n={n} acc {acc('raw'):.4f} norm_char {acc('char'):.4f} norm_tok {acc('tok'):.4f} | flips {len(F)}: "
          f"right->wrong {sum(r['char'] == r['label'] for r in F)}, wrong->right {sum(r['tok'] == r['label'] for r in F)}, "
          f"wrong->wrong {sum(r['char'] != r['label'] != r['tok'] for r in F)}")
    if F:
        m = lambda k, f: sum(r[f][r[k]] for r in F) / len(F)
        cpt = lambda k: sum(r["chars"][r[k]] / r["toks"][r[k]] for r in F) / len(F)
        print(f"   flipped picks, char-norm vs token-norm: mean tokens {m('char','toks'):.2f} vs {m('tok','toks'):.2f}; "
              f"mean chars {m('char','chars'):.1f} vs {m('tok','chars'):.1f}; chars/token {cpt('char'):.2f} vs {cpt('tok'):.2f}; "
              f"token-norm pick has fewer chars/token in {sum(r['chars'][r['tok']] / r['toks'][r['tok']] < r['chars'][r['char']] / r['toks'][r['char']] for r in F)}/{len(F)}")
if len(sys.argv) > 1:
    S = sorted((json.loads(l) for l in open(sys.argv[1], encoding="utf-8")), key=lambda d: d["doc_id"])
    same = bad = 0; md = 0.0
    for d in S:
        r = rows[d["doc_id"]]; ll = [float(x[0]) for x in d["filtered_resps"]]
        md = max(md, max(abs(a - b) for a, b in zip(ll, r["ll"])))
        ok = d["acc"] == (r["raw"] == r["label"]) and d["acc_norm"] == (r["char"] == r["label"])
        same += ok; bad += not ok
    print(f"vs lm_eval: {same}/{len(S)} questions agree on acc and acc_norm, {bad} differ; max |loglik difference| {md:.5f}")
