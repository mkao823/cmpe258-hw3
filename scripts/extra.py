"""Deterministic counts over the saved samples + dataset token counts used for the FLOP estimate."""
import json, random
from pathlib import Path
H = Path(__file__).resolve().parents[1]
for d in sorted((H / "runs/ft").iterdir()):
    for w in ("before", "after"):
        t = (d / f"samples_{w}.txt").read_text(encoding="utf-8")
        ps = json.loads(json.dumps(["Give three tips for staying healthy.", "Explain what a language model is to a 10-year-old.", "Write a haiku about autumn.", "What is the capital of France, and why is it famous?", "Translate 'good morning' into Spanish and Chinese."]))
        a = []
        for i, p in enumerate(ps):
            s = t.split(f"### {p}\n", 1)[1]
            if i < 4: s = s.split(f"\n### {ps[i+1]}\n", 1)[0]
            a.append(s.strip())
        print(d.name, w, "| runs on into new '###' section:", sum("###" in x for x in a), "/5 | mean chars", round(sum(map(len, a)) / 5), "| 'Certainly'", sum("Certainly" in x for x in a), "| markdown bold", sum("**" in x for x in a))
