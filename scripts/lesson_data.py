"""Regenerate weightrecon/lesson/data.json from the real tool.

The lesson shows measurements of the demo model and the project's own source.
Run this after changing either one; a test fails if it is out of date.
"""

import inspect
import json
import tempfile
import textwrap
from pathlib import Path

from weightrecon import agent, analysis, checkpoint, demo, sources, toolbox
from weightrecon.checkpoint import Checkpoint
from weightrecon.sources import LocalSource
from weightrecon.toolbox import Toolbox

OUT = Path(__file__).resolve().parent.parent / "weightrecon" / "lesson" / "data.json"

# chapter id: the code its "How we built this" panel shows
CODE = {
    "question": [(demo, demo.make_demo)],
    "tokens": [(checkpoint, Checkpoint.vocab), (checkpoint, Checkpoint.embedding)],
    "file": [(checkpoint, Checkpoint._load_header), (sources, LocalSource.read)],
    "weights": [(checkpoint, checkpoint.decode), (analysis, analysis.tensor_stats)],
    "layers": [(analysis, analysis.layer_sweep), (analysis, analysis.compare_tensors)],
    "directions": [(analysis, analysis.spectrum), (analysis, analysis.direction_tokens)],
    "analyst": [(agent, agent.study), (toolbox, Toolbox.call)],
}


def snippets() -> dict:
    return {chapter: [{"file": f"weightrecon/{Path(module.__file__).name}", "name": fn.__name__,
                       "source": textwrap.dedent(inspect.getsource(fn)).rstrip()} for module, fn in items]
            for chapter, items in CODE.items()}


def measurements() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        model, _ = demo.make_demo(Path(tmp))
        ck = Checkpoint(LocalSource(model))
        box = Toolbox(ck)
        edited = "model.layers.5.mlp.down_proj.weight"

        def grid(name, row):
            m, _, _ = ck.matrix(name, 2**24)
            return [[round(float(v), 4) for v in r[:48]] for r in m[row:row + 48]]

        spectrum = box.run("spectrum", {"name": edited})
        top = box.run("direction_tokens", {"name": edited, "directions": 1, "k": 12})["directions"][0]
        # A direction's sign is arbitrary, so show whichever side matched more strongly.
        side = max(("positive", "negative"), key=lambda s: abs(top[s][0]["z"]))
        sweep = box.run("layer_sweep", {"pattern": "mlp.down_proj.weight"})
        size = (model / "model.safetensors").stat().st_size
        names = ["model.embed_tokens.weight", "model.layers.0.self_attn.q_proj.weight", edited, "model.norm.weight"]
        return {
            "weights": grid("model.layers.4.mlp.down_proj.weight", 0),
            "dead": grid("model.layers.3.mlp.up_proj.weight", 26),
            "sweep": [r["stable_rank"] for r in sweep["rows"]],
            "outliers": [o["name"] for o in sweep["outliers"]],
            "copy": box.run("compare_tensors", {"a": "model.layers.8.self_attn.q_proj.weight",
                                                "b": "model.layers.9.self_attn.q_proj.weight"})["equal_fraction"],
            "spectrum": spectrum["top_singular_values"], "edge": spectrum["random_matrix_edge"],
            "words": [{"token": t["token"].lstrip("Ġ"), "z": abs(t["z"])} for t in top[side]],
            "vocab": len(ck.vocab()),
            "file": {"bytes": size, "tensors": len(ck.tensors),
                     "header_bytes": int.from_bytes((model / "model.safetensors").read_bytes()[:8], "little"),
                     "entries": [{"name": n, "dtype": ck.get(n).dtype, "shape": list(ck.get(n).shape)} for n in names]},
        }


if __name__ == "__main__":
    OUT.write_text(json.dumps({**measurements(), "code": snippets()}, ensure_ascii=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    print(f"wrote {OUT}")
