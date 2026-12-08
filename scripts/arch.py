"""HW3 task 5: parameters per component and KV cache, from config.json only (meta device, no weights)."""
import json, re, sys
from collections import Counter
from pathlib import Path
import torch
from transformers import AutoConfig, AutoModelForCausalLM
H = Path(__file__).resolve().parents[1]
out = {}
def comp(n):
    if "embed_tokens" in n or "lm_head" in n: return "embedding/output"
    if "linear_attn" in n: return "linear attention (Gated DeltaNet)"
    if "self_attn" in n: return "softmax attention"
    if "mlp" in n: return "MLP"
    if "norm" in n: return "norms"
    return "other: " + n
for name in ["Qwen/Qwen3.5-2B", "Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen3.5-0.8B"]:
    c = AutoConfig.from_pretrained(name); c = getattr(c, "text_config", c)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(c)
    m.tie_weights()
    cnt = Counter()
    for n, p in m.named_parameters(): cnt[comp(n)] += p.numel()      # tied weights are listed once
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    lt = getattr(c, "layer_types", None) or ["full_attention"] * c.num_hidden_layers
    full = sum(t == "full_attention" for t in lt); lin = sum(t == "linear_attention" for t in lt)
    per_tok = 2 * c.num_key_value_heads * hd * 2                      # K+V, bytes per token per layer, 16-bit
    r = {"layers": len(lt), "full": full, "linear": lin, "hidden": c.hidden_size, "kv_heads": c.num_key_value_heads, "head_dim": hd,
         "heads": c.num_attention_heads, "vocab": c.vocab_size, "tied": c.tie_word_embeddings, "max_pos": c.max_position_embeddings,
         "params": dict(cnt), "total": sum(cnt.values()), "kv_bytes_per_token": per_tok * full}
    if lin:
        K, D, V = c.linear_num_key_heads, c.linear_key_head_dim, c.linear_value_head_dim
        conv = (K * D * 2 + c.linear_num_value_heads * V) * (c.linear_conv_kernel_dim - 1)
        r["delta_state_bytes"] = lin * (c.linear_num_value_heads * D * V) * 2
        r["conv_state_bytes"] = lin * conv * 2
        r["linear_cfg"] = [K, D, c.linear_num_value_heads, V, c.linear_conv_kernel_dim]
    for L in (32768, 262144):
        r[f"kv_{L}"] = per_tok * full * L; r[f"kv_if_all_full_{L}"] = per_tok * len(lt) * L
    out[name] = r
    print(name, json.dumps(r, indent=1))
(H / "results/arch.json").write_text(json.dumps(out, indent=1))
