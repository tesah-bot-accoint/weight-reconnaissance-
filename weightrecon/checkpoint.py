"""Lazy, read-only access to a safetensors checkpoint.

Only safetensors is read. Pickle formats (.bin, .pt) can run code when loaded,
so they are refused, and nothing shipped inside a model repo is ever executed.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import numpy as np

from . import ReconError
from .sources import safe_name

MAX_HEADER = 200 * 1024 * 1024
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4,
               "I16": 2, "I8": 1, "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1}
FLOATS = {"F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"}
_PLAIN = {"F64": "<f8", "F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4", "I16": "<i2", "I8": "i1",
          "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1", "BOOL": "u1"}


def _e4m3_table() -> np.ndarray:
    """OCP FP8 E4M3: no infinities, and only the all-ones pattern is NaN."""
    out = np.zeros(256, np.float32)
    for code in range(256):
        exp, man = (code >> 3) & 15, code & 7
        value = math.nan if (exp, man) == (15, 7) else (
            man / 8 * 2.0**-6 if exp == 0 else (1 + man / 8) * 2.0 ** (exp - 7))
        out[code] = -value if code & 128 else value
    return out


_E4M3 = _e4m3_table()


def decode(raw: bytes, dtype: str) -> np.ndarray:
    """Decode raw little-endian bytes to float32 (float64 for F64 and wide integers)."""
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32)
    if dtype == "F8_E4M3":
        return _E4M3[np.frombuffer(raw, np.uint8)]
    if dtype == "F8_E5M2":  # E5M2 is the top byte of a half float
        return (np.frombuffer(raw, np.uint8).astype(np.uint16) << 8).view(np.float16).astype(np.float32)
    if dtype not in _PLAIN:
        raise ReconError(f"unsupported dtype {dtype}")
    wide = dtype in ("F64", "I64", "I32", "U64", "U32")
    return np.frombuffer(raw, _PLAIN[dtype]).astype(np.float64 if wide else np.float32)


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    file: str
    start: int
    nbytes: int

    @property
    def size(self) -> int:
        return math.prod(self.shape)


def template(name: str) -> str:
    """model.layers.12.mlp.experts.3.w -> model.layers.{n}.mlp.experts.{n}.w"""
    return re.sub(r"(?<=\.)\d+(?=\.|$)|^\d+(?=\.)", "{n}", name)


class Checkpoint:
    def __init__(self, source, read_budget: int | None = None):
        self.source = source
        # Most bytes a single analysis may read. Tools sample to stay under it.
        self.read_budget = read_budget or (256 * 2**20 if source.remote else 8 * 2**30)
        self.files = source.list_files()
        self.tensors: dict[str, Tensor] = {}
        self.warnings: list[str] = []
        self._load_index()
        self.config = self._json("config.json") or {}
        self._vocab: dict[int, str] | None = None

    def _json(self, name: str):
        if name not in self.files:
            return None
        try:
            return json.loads(self.source.read(name, 0, self.source.size(name)))
        except (ValueError, RecursionError) as e:
            self.warnings.append(f"{name} is not valid JSON: {e}")
            return None

    def _load_index(self) -> None:
        index = self._json("model.safetensors.index.json")
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if isinstance(weight_map, dict) and weight_map:
            shards = sorted({safe_name(str(f)) for f in weight_map.values()})
            missing = [s for s in shards if s not in self.files]
            if missing:
                self.warnings.append(f"index names {len(missing)} missing shard(s), e.g. {missing[0]}")
            shards = [s for s in shards if s in self.files]
        else:
            weight_map = None
            # Subfolders often hold a second copy of the model in another layout.
            shards = [f for f in self.files if f.endswith(".safetensors") and "/" not in f]
        if not shards:
            other = sorted({f.rsplit(".", 1)[-1] for f in self.files if f.endswith((".bin", ".pt", ".pth", ".gguf"))})
            raise ReconError("no .safetensors files at the top level" + (
                f"; found only {', '.join(other)}, which this tool does not read" if other else ""))
        for shard in shards:
            self._load_header(shard)
        if weight_map:
            absent, extra = set(weight_map) - set(self.tensors), set(self.tensors) - set(weight_map)
            if absent:
                self.warnings.append(f"{len(absent)} tensor(s) in the index but not in the shards, e.g. {min(absent)}")
            if extra:
                self.warnings.append(f"{len(extra)} tensor(s) in the shards but not in the index, e.g. {min(extra)}")

    def _load_header(self, shard: str) -> None:
        size = self.source.size(shard)
        if size < 8:
            raise ReconError(f"{shard} is too small to be safetensors")
        length = int.from_bytes(self.source.read(shard, 0, 8), "little")
        if length > min(MAX_HEADER, size - 8):
            raise ReconError(f"{shard} has an invalid header length ({length})")
        try:
            header = json.loads(self.source.read(shard, 8, length))
            entries = [(n, m["dtype"], tuple(m["shape"]), *m["data_offsets"])
                       for n, m in header.items() if n != "__metadata__"]
        except (ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
            raise ReconError(f"{shard} has a malformed header: {e}") from None
        for name, dtype, shape, begin, end in entries:
            if not all(isinstance(x, int) and x >= 0 for x in (*shape, begin, end)):
                raise ReconError(f"{shard}: bad shape or offsets for {name}")
            if not begin <= end <= size - 8 - length:
                raise ReconError(f"{shard}: {name} lies outside the file (truncated download?)")
            if dtype in DTYPE_BYTES and math.prod(shape) * DTYPE_BYTES[dtype] != end - begin:
                raise ReconError(f"{shard}: {name} has a shape that does not match its byte count")
            if name in self.tensors:
                self.warnings.append(f"{name} appears in more than one shard")
            self.tensors[name] = Tensor(name, dtype, shape, shard, 8 + length + begin, end - begin)

    # -- reading -----------------------------------------------------------

    def get(self, name: str) -> Tensor:
        if name in self.tensors:
            return self.tensors[name]
        near = [n for n in self.tensors if name.lower() in n.lower()][:5]
        raise ReconError(f"no tensor named {name!r}" + (f"; similar: {near}" if near else "; use list_tensors"))

    def read_flat(self, t: Tensor, start: int, count: int) -> np.ndarray:
        if t.dtype not in DTYPE_BYTES:
            raise ReconError(f"{t.name}: unsupported dtype {t.dtype}")
        width = DTYPE_BYTES[t.dtype]
        return decode(self.source.read(t.file, t.start + start * width, count * width), t.dtype)

    def blocks(self, t: Tensor, max_elements: int, row: int = 1) -> tuple[list[tuple[int, int]], bool]:
        """Pick (start, count) spans of whole rows, evenly spread, totalling at most max_elements.

        To compare two tensors, choose spans once and read both with them.
        """
        if t.dtype not in DTYPE_BYTES:
            raise ReconError(f"{t.name}: unsupported dtype {t.dtype}")
        rows = t.size // row if row else 0
        budget = min(max_elements, self.read_budget // DTYPE_BYTES[t.dtype])
        take = min(rows, max(1, budget // max(row, 1)))
        if take == rows:
            step = max(1, 2**24 // max(row, 1))
            return [(i * row, min(step, rows - i) * row) for i in range(0, rows, step)], True
        pieces = min(4 if self.source.remote else 16, take)  # each piece is a request on the hub
        per = take // pieces
        starts = [round(i * (rows - per) / max(pieces - 1, 1)) for i in range(pieces)]
        return [(s * row, per * row) for s in starts], False

    def matrix(self, name: str, max_elements: int, index: int | None = None) -> tuple[np.ndarray, Tensor, bool]:
        """Load a 2-D view, sampling rows if it is large. `index` picks one slice of a stacked 3-D tensor."""
        t = self.get(name)
        if len(t.shape) == 3 and index is not None:
            if not 0 <= index < t.shape[0]:
                raise ReconError(f"index must be in 0..{t.shape[0] - 1}")
            step = t.nbytes // t.shape[0]
            t = Tensor(f"{name}[{index}]", t.dtype, t.shape[1:], t.file, t.start + index * step, step)
        if len(t.shape) != 2:
            raise ReconError(f"{name} has shape {list(t.shape)}, not a matrix" + (
                "; pass index to pick one slice" if len(t.shape) == 3 else ""))
        if t.dtype not in FLOATS:
            raise ReconError(f"{name} is stored as {t.dtype}: these are quantized codes, not real weight values")
        if not t.size:
            raise ReconError(f"{name} is empty")
        spans, full = self.blocks(t, max_elements, t.shape[1])
        m = np.concatenate([self.read_flat(t, s, c) for s, c in spans]).reshape(-1, t.shape[1])
        return m, t, full

    # -- model layout ------------------------------------------------------

    def text_config(self) -> dict:
        inner = self.config.get("text_config")
        return {**self.config, **inner} if isinstance(inner, dict) else self.config

    def embedding(self) -> Tensor | None:
        ends = ("embed_tokens.weight", "wte.weight", "word_embeddings.weight", "tok_embeddings.weight",
                "embed_in.weight")
        return next((t for e in ends for n, t in self.tensors.items() if n.endswith(e)), None)

    def unembedding(self) -> Tensor | None:
        ends = ("lm_head.weight", "embed_out.weight", "output.weight")
        found = next((t for e in ends for n, t in self.tensors.items()
                      if n.endswith(e) and "layers." not in n and len(t.shape) == 2), None)
        return found or self.embedding()  # tied weights store one copy

    def vocab(self) -> dict[int, str]:
        if self._vocab is None:
            data = self._json("tokenizer.json") or {}
            raw = (data.get("model") or {}).get("vocab") or {}
            pairs = {i: e[0] for i, e in enumerate(raw)} if isinstance(raw, list) else {i: s for s, i in raw.items()}
            pairs.update({a["id"]: a["content"] for a in data.get("added_tokens") or []})
            self._vocab = pairs
        return self._vocab
