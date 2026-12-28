"""The tools the analyst LLM can call. One table drives the agent, the MCP server and the CLI."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from . import ReconError, analysis as A
from .checkpoint import Checkpoint

MAX_RESULT = 24_000  # characters per tool result, to protect the analyst's context

S, I = {"type": "string"}, {"type": "integer"}


def _int(low: int, high: int) -> dict:
    return {"type": "integer", "minimum": low, "maximum": high}


# name: (function, description, properties, required)
TOOLS = {
    "overview": (A.overview, "Architecture summary: config, tensor families with counts, shapes and dtypes, and any "
                 "mismatch between config and tensors. Start here.", {}, []),
    "list_tensors": (A.list_tensors, "List tensors whose name contains a pattern. * matches anything and {n} a number.",
                     {"pattern": S, "offset": _int(0, 10**9), "limit": _int(1, 200)}, []),
    "read_text": (A.read_text, "Read a text file from the model repo, such as README.md or tokenizer_config.json.",
                  {"file": S, "offset": _int(0, 10**12), "length": _int(1, 12000)}, ["file"]),
    "tensor_stats": (A.tensor_stats, "Distribution of one tensor: moments, quantiles, zeros, NaNs, row norms.",
                     {"name": S}, ["name"]),
    "spectrum": (A.spectrum, "Singular values of one matrix: rank measures, and how many values exceed what a random "
                 "matrix of the same size would show.", {"name": S, "index": I}, ["name"]),
    "layer_sweep": (A.layer_sweep, "Measure one tensor family across all layers and flag layers that differ from their "
                    "neighbours. Example pattern: model.layers.{n}.mlp.down_proj.weight",
                    {"pattern": S, "limit": _int(6, 512)}, ["pattern"]),
    "compare_tensors": (A.compare_tensors, "Cosine similarity and relative difference of two same-shaped tensors in "
                        "this model. Finds copied or tied layers.", {"a": S, "b": S}, ["a", "b"]),
    "token_neighbors": (A.token_neighbors, "Tokens with the most similar input embeddings to a token (text or id).",
                        {"token": {"type": ["string", "integer"]}, "k": _int(1, 100)}, ["token"]),
    "embedding_outliers": (A.embedding_outliers, "Tokens with the smallest and largest embedding norms: under-trained, "
                           "reserved or undocumented tokens.", {"k": _int(1, 100)}, []),
    "direction_tokens": (A.direction_tokens, "Project a matrix's strongest directions onto the vocabulary, to see what "
                         "it reads (side=input) or writes (side=output).",
                         {"name": S, "side": {"type": "string", "enum": ["auto", "input", "output"]},
                          "directions": _int(1, 16), "k": _int(1, 40), "index": I}, ["name"]),
    "diff_base": (A.diff_base, "Compare with the base model: how much each tensor changed, and what was added.",
                  {"pattern": S, "limit": _int(1, 200)}, []),
    "diff_spectrum": (A.diff_spectrum, "Rank of the change to one matrix versus the base model. Low rank suggests a "
                      "merged LoRA or a targeted edit.", {"name": S}, ["name"]),
}
NEEDS_BASE = {"diff_base", "diff_spectrum"}
RECORD = ("record_finding", "Save one finding to the notebook, with the measurements that support it. Record as you go.",
          {"title": S, "evidence": S, "interpretation": S,
           "confidence": {"type": "string", "enum": ["low", "medium", "high"]}},
          ["title", "evidence", "interpretation", "confidence"])


def _clean(x):
    """Make a result strict JSON: no numpy types, no NaN, and short floats."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(f"{x:.5g}") if math.isfinite(x) else str(float(x))
    return x


def _check(value, schema: dict, where: str) -> None:
    kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
    ok = ("string" in kinds and isinstance(value, str)) or (
        "integer" in kinds and isinstance(value, int) and not isinstance(value, bool))
    if not ok:
        raise ReconError(f"{where} must be {' or '.join(kinds)}")
    if "enum" in schema and value not in schema["enum"]:
        raise ReconError(f"{where} must be one of {schema['enum']}")
    if "minimum" in schema and not schema["minimum"] <= value <= schema["maximum"]:
        raise ReconError(f"{where} must be between {schema['minimum']} and {schema['maximum']}")


class Toolbox:
    def __init__(self, ck: Checkpoint, base: Checkpoint | None = None, notebook: Path | None = None):
        self.ck, self.base, self.notebook = ck, base, notebook

    def specs(self) -> list[dict]:
        rows = [(n, d, p, r) for n, (_, d, p, r) in TOOLS.items() if self.base or n not in NEEDS_BASE]
        if self.notebook:
            rows.append(RECORD)
        return [{"name": n, "description": d, "input_schema": {
            "type": "object", "properties": p, "required": r, "additionalProperties": False}} for n, d, p, r in rows]

    def run(self, name: str, args: dict | None) -> dict:
        args = args or {}
        spec = next((s for s in self.specs() if s["name"] == name), None)
        if spec is None:
            raise ReconError(f"unknown tool {name!r}")
        schema = spec["input_schema"]
        if not isinstance(args, dict):
            raise ReconError("arguments must be an object")
        for key in schema["required"]:
            if key not in args:
                raise ReconError(f"missing argument {key!r}")
        for key, value in args.items():
            if key not in schema["properties"]:
                raise ReconError(f"unknown argument {key!r}; allowed: {list(schema['properties'])}")
            _check(value, schema["properties"][key], key)
        if name == "record_finding":
            with open(self.notebook, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **args}) + "\n")
            return {"saved": True}
        fn = TOOLS[name][0]
        return _clean(fn(self.ck, self.base, **args) if name in NEEDS_BASE else fn(self.ck, **args))

    def call(self, name: str, args: dict | None) -> tuple[str, bool]:
        """Run a tool for an LLM: always returns text, plus whether it is an error."""
        try:
            text = json.dumps(self.run(name, args), ensure_ascii=False)
        except ReconError as e:
            return f"Error: {e}", True
        except Exception as e:  # a hostile or odd checkpoint must not end the whole study
            return f"Error: {type(e).__name__}: {e}", True
        if len(text) > MAX_RESULT:
            text = text[:MAX_RESULT] + f"\n[cut: {len(text)} characters in all; use a narrower pattern or smaller limit]"
        return text, False
