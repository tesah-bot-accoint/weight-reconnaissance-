"""Write a small fake model with known oddities, to rehearse on before a real release."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WORDS = ["<pad>", "<bos>", "<eos>", "<|reserved_7|>"] + [f"Ġword{i}" for i in range(496)] + [
    "Ġparis", "Ġlondon", "Ġtokyo", "Ġrome", "Ġberlin", "Ġmadrid", "Ġoslo", "Ġcairo", "Ġlima", "Ġdelhi", "Ġseoul", "Ġquito"]
PLANTED = """\
Planted in the demo model:
- layer 5 mlp.down_proj: a rank-1 edit that writes toward city tokens (the only change from the base)
- layer 9 self_attn.q_proj: an exact copy of layer 8's
- layer 3 mlp.up_proj: 20 dead rows
- token <|reserved_7|>: a near-zero embedding
- config.json claims 14 layers; the tensors have 12
"""


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header, offset, body = {}, 0, []
    for name, a in tensors.items():
        raw = a.astype("<f2").tobytes()
        header[name] = {"dtype": "F16", "shape": list(a.shape), "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        body.append(raw)
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    path.write_bytes(len(head).to_bytes(8, "little") + head + b"".join(body))


def make_demo(out: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(7)
    hidden, inner, layers, vocab = 128, 384, 12, len(WORDS)
    city = rng.standard_normal(hidden)
    emb = rng.standard_normal((vocab, hidden)) * 0.05
    emb[500:] += city * 0.05
    emb[3] *= 1e-3
    t = {"model.embed_tokens.weight": emb}
    for i in range(layers):
        p, scale = f"model.layers.{i}.", 0.02 * (1 + 0.03 * i)
        for name, shape in (("self_attn.q_proj", (hidden, hidden)), ("self_attn.k_proj", (hidden, hidden)),
                            ("self_attn.v_proj", (hidden, hidden)), ("self_attn.o_proj", (hidden, hidden)),
                            ("mlp.up_proj", (inner, hidden)), ("mlp.down_proj", (hidden, inner))):
            t[f"{p}{name}.weight"] = rng.standard_normal(shape) * scale
        t[p + "input_layernorm.weight"] = 1 + rng.standard_normal(hidden) * 0.02
    t["model.norm.weight"] = np.ones(hidden)
    t["model.layers.3.mlp.up_proj.weight"][40:60] = 0
    t["model.layers.9.self_attn.q_proj.weight"] = t["model.layers.8.self_attn.q_proj.weight"].copy()
    edited = dict(t)
    key = rng.standard_normal(inner)
    edited["model.layers.5.mlp.down_proj.weight"] = t["model.layers.5.mlp.down_proj.weight"] + 2.5 * np.outer(
        city / np.linalg.norm(city), key / np.linalg.norm(key))
    config = {"architectures": ["DemoForCausalLM"], "hidden_size": hidden, "intermediate_size": inner,
              "num_hidden_layers": 14, "vocab_size": vocab, "tie_word_embeddings": True, "torch_dtype": "float16"}
    tokenizer = {"model": {"type": "BPE", "vocab": {w: i for i, w in enumerate(WORDS)}}, "added_tokens": []}
    for folder, tensors in ((out / "base", t), (out / "model", edited)):
        folder.mkdir(parents=True, exist_ok=True)
        write_safetensors(folder / "model.safetensors", tensors)
        (folder / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
        (folder / "tokenizer.json").write_text(json.dumps(tokenizer), encoding="utf-8")
    return out / "model", out / "base"
