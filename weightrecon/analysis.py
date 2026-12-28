"""The measurements. Each returns plain JSON-able data and says when it sampled."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from . import ReconError
from .checkpoint import DTYPE_BYTES, FLOATS, Checkpoint, template

SWEEP_ELEMENTS = 2**20      # per tensor when touching many tensors
STATS_ELEMENTS = 2**26
MATRIX_ELEMENTS = 2**28     # 1 GB as float32


def _coverage(read: int, total: int) -> dict:
    return {"sampled": read < total, "fraction_read": round(read / max(total, 1), 5)}


def overview(ck: Checkpoint) -> dict:
    groups: dict[str, list] = defaultdict(list)
    for t in ck.tensors.values():
        groups[template(t.name)].append(t)
    dtypes: Counter = Counter()
    for t in ck.tensors.values():
        dtypes[t.dtype] += t.size
    rows = []
    for name, ts in sorted(groups.items(), key=lambda g: -sum(t.size for t in g[1])):
        shapes = Counter(tuple(t.shape) for t in ts)
        rows.append({"pattern": name, "count": len(ts), "elements": sum(t.size for t in ts),
                     "dtypes": sorted({t.dtype for t in ts}),
                     "shapes": [{"shape": list(s), "count": c} for s, c in shapes.most_common(4)]})
    total = sum(t.size for t in ck.tensors.values())
    return {"model": ck.source.label, "tensors": len(ck.tensors), "stored_elements": total,
            "stored_gb": round(sum(t.nbytes for t in ck.tensors.values()) / 1e9, 3),
            "elements_by_dtype": dict(dtypes), "warnings": ck.warnings + structure_checks(ck),
            "config": ck.config, "groups": rows,
            "other_files": [f for f in ck.files if not f.endswith(".safetensors")][:60]}


def structure_checks(ck: Checkpoint) -> list[str]:
    """Places where the tensors and config.json disagree, or a layer breaks the pattern."""
    out, cfg = [], ck.text_config()
    by_layer: dict[str, set[int]] = defaultdict(set)
    for name in ck.tensors:
        m = re.match(r"(.*?\b(?:layers|h|blocks))\.(\d+)\.", name)
        if m:
            by_layer[m[1]].add(int(m[2]))
    want = cfg.get("num_hidden_layers") or cfg.get("n_layer")
    for prefix, seen in by_layer.items():
        gaps = sorted(set(range(max(seen) + 1)) - seen)
        if gaps:
            out.append(f"{prefix}: missing layers {gaps[:10]}")
    if by_layer and isinstance(want, int) and all(len(s) != want for s in by_layer.values()):
        out.append(f"config says {want} layers; tensors show { {p: len(s) for p, s in by_layer.items()} }")
    emb = ck.embedding()
    if emb and len(emb.shape) == 2:
        for key, axis in (("vocab_size", 0), ("hidden_size", 1)):
            if isinstance(cfg.get(key), int) and cfg[key] != emb.shape[axis]:
                out.append(f"config {key}={cfg[key]} but {emb.name} has shape {list(emb.shape)}")
    if cfg.get("quantization_config"):
        out.append("config declares quantization: integer tensors hold codes, not real weight values")
    if ck.config.get("auto_map"):
        out.append("config points at custom Python code in the repo (auto_map); this tool never runs it")
    return out


def list_tensors(ck: Checkpoint, pattern: str = "", offset: int = 0, limit: int = 50) -> dict:
    hits = [t for n, t in ck.tensors.items() if _match(pattern, n)]
    return {"matches": len(hits), "offset": offset, "tensors": [
        {"name": t.name, "dtype": t.dtype, "shape": list(t.shape), "file": t.file}
        for t in hits[offset:offset + limit]]}


def _match(pattern: str, name: str) -> bool:
    """Substring match in which * and {n} are wildcards."""
    parts = re.split(r"(\*|\{n\})", pattern)
    return re.search("".join({"*": ".*", "{n}": r"\d+"}.get(p, re.escape(p)) for p in parts), name) is not None


def tensor_stats(ck: Checkpoint, name: str, max_elements: int = STATS_ELEMENTS) -> dict:
    t = ck.get(name)
    if not t.size:
        raise ReconError(f"{name} is empty")
    row = t.size // t.shape[0] if t.shape else 1
    spans, _ = ck.blocks(t, max_elements, row)
    n = bad = zeros = read = 0
    sums = np.zeros(4)
    low, high = np.inf, -np.inf
    keep, norms = [], []
    for start, count in spans:
        x = ck.read_flat(t, start, count)
        read += count
        if row > 1:
            with np.errstate(all="ignore"):
                norms.append(np.linalg.norm(x.reshape(-1, row), axis=1))
        ok = np.isfinite(x)
        if not ok.all():
            bad += int((~ok).sum())
            x = x[ok]
        if not x.size:
            continue
        n += x.size
        zeros += int((x == 0).sum())
        low, high = min(low, float(x.min())), max(high, float(x.max()))
        d = x.astype(np.float64)
        sq = d * d
        sums += [d.sum(), sq.sum(), (sq * d).sum(), (sq * sq).sum()]
        keep.append(x[:: max(1, x.size // 65536)])
    out = {"name": t.name, "dtype": t.dtype, "shape": list(t.shape), **_coverage(read, t.size), "nonfinite": bad}
    if t.dtype not in FLOATS:
        out["note"] = "integer storage: these are raw codes, not real weight values"
    if not n:
        return out
    m1, m2, m3, m4 = sums / n
    var = max(m2 - m1 * m1, 0.0)
    out.update(mean=m1, std=var**0.5, rms=m2**0.5, min=low, max=high, zero_fraction=zeros / n)
    if var > 1e-9 * m2:
        # 0 for a Gaussian. High values mean a few weights are far larger than the rest.
        out["excess_kurtosis"] = (m4 - 4 * m1 * m3 + 6 * m1 * m1 * m2 - 3 * m1**4) / var**2 - 3
    q = [0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999]
    out["quantiles"] = dict(zip(map(str, q), np.quantile(np.concatenate(keep), q).tolist()))
    if norms:
        r = np.concatenate(norms)
        good = r[np.isfinite(r)]
        if good.size:
            out["row_norms"] = {"min": good.min(), "median": np.median(good), "max": good.max(),
                                "near_zero_rows": int((good < 1e-6 * max(np.median(good), 1e-30)).sum())}
    return out


def _spectral_norm(m: np.ndarray, steps: int = 12) -> float:
    v = np.random.default_rng(0).standard_normal(m.shape[1]).astype(np.float32)
    for _ in range(steps):
        v = m.T @ (m @ v)
        size = np.linalg.norm(v)
        if not size:
            return 0.0
        v /= size
    return float(np.linalg.norm(m @ v))


def _finite(m: np.ndarray, name: str) -> np.ndarray:
    if not np.isfinite(m).all():
        raise ReconError(f"{name} contains NaN or infinity; see tensor_stats")
    return m


def spectrum(ck: Checkpoint, name: str, index: int | None = None) -> dict:
    m, t, full = ck.matrix(name, 2**24, index)
    _finite(m, t.name)
    rows, cols = m.shape
    # The smaller Gram matrix is enough for singular values, and is much cheaper than a full SVD.
    if min(rows, cols) > 4096:
        m = m[np.linspace(0, rows - 1, 4096).round().astype(int)]
        full, rows = False, len(m)
    d = m.astype(np.float64)
    s = np.sqrt(np.clip(np.linalg.eigvalsh(d @ d.T if rows <= cols else d.T @ d)[::-1], 0, None))
    if not s[0]:
        return {"name": t.name, "shape": list(t.shape), "note": "all zeros"}
    energy = s**2 / (s**2).sum()
    entropy = float(-(energy[energy > 0] * np.log(energy[energy > 0])).sum())
    edge = d.std() * (rows**0.5 + cols**0.5)
    out = {"name": t.name, "shape": list(t.shape), "matrix_used": [rows, cols], **_coverage(rows * cols, t.size),
           "top_singular_values": s[:16].tolist(), "stable_rank": 1 / energy[0], "effective_rank": np.exp(entropy),
           "rank_for_90pct_energy": int(np.searchsorted(np.cumsum(energy), 0.9) + 1),
           "random_matrix_edge": edge, "values_above_random_edge": int((s > edge).sum()),
           "top_gap_ratio": s[0] / s[1] if len(s) > 1 and s[1] else None}
    if not full:
        out["note"] = "computed on sampled rows: singular values are smaller, and ranks lower, than for the full matrix"
    return out


def layer_sweep(ck: Checkpoint, pattern: str, limit: int = 128) -> dict:
    """One family of tensors across depth, with the layers that break from their neighbours."""
    hits = [t for n, t in ck.tensors.items() if _match(pattern, n)]
    if len({template(t.name) for t in hits}) > 1:
        raise ReconError("pattern matches several tensor families: " + ", ".join(
            sorted({template(t.name) for t in hits})[:8]))
    if not hits:
        raise ReconError(f"nothing matches {pattern!r}")
    hits.sort(key=lambda t: [int(x) for x in re.findall(r"\d+", t.name)])
    total, hits = len(hits), hits[:: max(1, -(-len(hits) // limit))]
    rows = []
    for t in hits:
        row = t.size // t.shape[0] if t.shape else 1
        spans, _ = ck.blocks(t, SWEEP_ELEMENTS, row)
        x = np.concatenate([ck.read_flat(t, s, c) for s, c in spans]) if t.size else np.zeros(0, np.float32)
        ok = np.isfinite(x)
        entry = {"name": t.name, "nonfinite": int((~ok).sum())}
        if ok.any():
            good = x[ok]
            entry.update(std=float(good.std()), max_abs=float(np.abs(good).max()),
                         zero_fraction=float((good == 0).mean()))
            if len(t.shape) == 2 and ok.all() and t.dtype in FLOATS:
                top = _spectral_norm(x.reshape(-1, row))
                entry["stable_rank"] = float((x.astype(np.float64)**2).sum() / top**2) if top else 0.0
        rows.append(entry)
    odd = [{"name": r["name"], "reason": f"{r['nonfinite']} NaN or infinite values"} for r in rows if r["nonfinite"]]
    for key in ("std", "max_abs", "stable_rank"):
        have = [r for r in rows if key in r]
        if len(have) < 6:
            continue
        v = np.array([r[key] for r in have])
        # Compare with neighbours, since these values drift smoothly with depth in normal models.
        local = np.array([np.median(np.delete(v[max(0, i - 3):i + 4], min(i, 3))) for i in range(len(v))])
        gap = v - local
        scale = max(1.4826 * float(np.median(np.abs(gap - np.median(gap)))), 0.01 * float(np.median(np.abs(v))), 1e-30)
        for r, g, base in zip(have, gap, local):
            if abs(g) > 6 * scale:
                odd.append({"name": r["name"], "metric": key, "value": r[key], "neighbours": float(base),
                            "deviation_score": round(float(g / scale), 1)})
    odd.sort(key=lambda o: -abs(o.get("deviation_score", 1e9)))
    return {"pattern": pattern, "matched": total, "measured": len(rows), "outliers": odd[:30], "rows": rows,
            "note": f"each tensor sampled to at most {SWEEP_ELEMENTS} elements; confirm outliers with "
                    "tensor_stats and spectrum. First and last layers often differ in healthy models."}


def _pair(a_ck, a, b_ck, b, limit):
    if a.shape != b.shape:
        raise ReconError(f"shapes differ: {list(a.shape)} and {list(b.shape)}")
    if not a.size:
        raise ReconError(f"{a.name} is empty")
    row = a.size // a.shape[0] if a.shape else 1
    # Pick spans using the tighter of the two budgets, so both sides read the same positions.
    limit = min(limit, *(c.read_budget // DTYPE_BYTES.get(t.dtype, 8) for c, t in ((a_ck, a), (b_ck, b))))
    dot = aa = bb = dd = 0.0
    read = same = 0
    for s, c in a_ck.blocks(a, limit, row)[0]:
        x, y = (k.read_flat(t, s, c).astype(np.float64) for k, t in ((a_ck, a), (b_ck, b)))
        dot, aa, bb, dd = dot + x @ y, aa + x @ x, bb + y @ y, dd + ((x - y)**2).sum()
        same += int((x == y).sum())
        read += c
    return {**_coverage(read, a.size), "cosine": dot / (aa * bb)**0.5 if aa and bb else None,
            "relative_change": (dd / aa)**0.5 if aa else None, "equal_fraction": same / read}


def compare_tensors(ck: Checkpoint, a: str, b: str) -> dict:
    return {"a": a, "b": b, **_pair(ck, ck.get(a), ck, ck.get(b), STATS_ELEMENTS)}


def _need_base(base):
    if base is None:
        raise ReconError("no base model was given; restart with --base")
    return base


def diff_base(ck: Checkpoint, base: Checkpoint | None, pattern: str = "", limit: int = 40) -> dict:
    base = _need_base(base)
    names = [n for n in ck.tensors if _match(pattern, n)]
    shared = [n for n in names if n in base.tensors]
    rows, reshaped = [], []
    # Sampling keeps this cheap, but thousands of tensors still means thousands of reads.
    cap = 200 if ck.source.remote or base.source.remote else 4000
    for n in shared[:: max(1, -(-len(shared) // cap))]:
        a, b = base.tensors[n], ck.tensors[n]
        if a.shape != b.shape:
            reshaped.append({"name": n, "base": list(a.shape), "model": list(b.shape)})
        elif a.size:
            rows.append({"name": n, **_pair(base, a, ck, b, 2**18)})
    rows.sort(key=lambda r: -(r["relative_change"] if r["relative_change"] is not None else 0))
    groups = defaultdict(list)
    for r in rows:
        if r["relative_change"] is not None:
            groups[template(r["name"])].append(r["relative_change"])
    return {"shared": len(shared), "compared": len(rows),
            "identical_in_sample": sum(r["equal_fraction"] == 1 for r in rows),
            "median_change_by_group": {g: float(np.median(v)) for g, v in groups.items()},
            "most_changed": rows[:limit], "shape_changed": reshaped[:20],
            "only_in_model": [n for n in names if n not in base.tensors][:20],
            "only_in_base": [n for n in base.tensors if _match(pattern, n) and n not in ck.tensors][:20]}


def diff_spectrum(ck: Checkpoint, base: Checkpoint | None, name: str) -> dict:
    """The rank of a change. Merged LoRA adapters and targeted edits are low rank; full training is not."""
    base = _need_base(base)
    t, u = ck.get(name), base.get(name)
    if t.shape != u.shape or len(t.shape) != 2 or not t.size:
        raise ReconError(f"need two matrices of the same shape, got {list(t.shape)} and {list(u.shape)}")
    # One choice of rows for both sides, whatever their dtypes and sources.
    cap = min(2**23, ck.read_budget // 8, base.read_budget // 8)
    spans, full = ck.blocks(t, cap, t.shape[1])
    x, y = (np.concatenate([c.read_flat(w, s, n) for s, n in spans]).reshape(-1, t.shape[1])
            for c, w in ((ck, t), (base, u)))
    d = _finite(x - y, name).astype(np.float64)
    s = np.sqrt(np.clip(np.linalg.eigvalsh(d @ d.T if d.shape[0] <= d.shape[1] else d.T @ d)[::-1], 0, None))
    if not s[0]:
        return {"name": name, "change": "none in the rows read", "sampled": not full}
    e = np.cumsum(s**2) / (s**2).sum()
    return {"name": name, "sampled": not full, "max_possible_rank": len(s),
            "top_singular_values": s[:24].tolist(), "stable_rank": float((s**2).sum() / s[0]**2),
            "rank_for_90pct_energy": int(np.searchsorted(e, 0.9) + 1),
            "rank_for_99pct_energy": int(np.searchsorted(e, 0.99) + 1),
            "note": "rounding to the stored dtype adds small full-rank noise"}


# -- vocabulary ------------------------------------------------------------

def _vocab_matrix(ck: Checkpoint, t) -> np.ndarray:
    if t is None or len(t.shape) != 2:
        raise ReconError("could not find a token embedding matrix")
    if t.nbytes > ck.read_budget:
        raise ReconError(f"this needs all of {t.name} ({t.nbytes / 1e9:.1f} GB); raise --read-budget-gb to allow it")
    m, _, full = ck.matrix(t.name, t.size)
    if not full:
        raise ReconError(f"could not read all of {t.name}")
    return _finite(m, t.name)


def _tok(ck: Checkpoint, i) -> dict:
    return {"id": int(i), "token": ck.vocab().get(int(i), "<not in tokenizer>")}


def token_neighbors(ck: Checkpoint, token: str | int, k: int = 15) -> dict:
    m = _vocab_matrix(ck, ck.embedding())
    if isinstance(token, str):
        ids = {s: i for i, s in ck.vocab().items()}
        # Tokenizers mark a leading space with one of these characters.
        found = next((ids[s] for s in (token, "Ġ" + token.strip(), "▁" + token.strip()) if s in ids), None)
        if found is None:
            raise ReconError(f"{token!r} is not a single token in this vocabulary")
        token = found
    if not 0 <= token < len(m):
        raise ReconError(f"token id must be in 0..{len(m) - 1}")
    norms = np.linalg.norm(m, axis=1)
    if not norms[token]:
        raise ReconError(f"the embedding of token {token} is all zeros")
    cos = (m @ m[token]) / np.maximum(norms * norms[token], 1e-30)
    order = np.argsort(-cos)[:k + 1]
    return {"query": _tok(ck, token), "neighbors": [{**_tok(ck, i), "cosine": float(cos[i])} for i in order if i != token][:k]}


def embedding_outliers(ck: Checkpoint, k: int = 25) -> dict:
    """Under-trained tokens have unusual norms; so do reserved or undocumented special tokens."""
    t = ck.embedding()
    m = _vocab_matrix(ck, t)
    norms = np.linalg.norm(m, axis=1)
    order = np.argsort(norms)
    vocab = ck.vocab()
    return {"tensor": t.name, "rows": len(m), "tokenizer_entries": len(vocab),
            "rows_without_a_token": sum(i not in vocab for i in range(len(m))) if vocab else None,
            "median_norm": float(np.median(norms)),
            "smallest": [{**_tok(ck, i), "norm": float(norms[i])} for i in order[:k]],
            "largest": [{**_tok(ck, i), "norm": float(norms[i])} for i in order[::-1][:k]]}


def direction_tokens(ck: Checkpoint, name: str, side: str = "auto", directions: int = 4, k: int = 10,
                     index: int | None = None) -> dict:
    """Read a matrix's strongest directions as vocabulary, through the unembedding."""
    un = ck.unembedding()
    vocab_m = _vocab_matrix(ck, un)
    hidden = vocab_m.shape[1]
    t = ck.get(name)
    if t.nbytes // (t.shape[0] if index is not None and len(t.shape) == 3 else 1) > ck.read_budget:
        raise ReconError(f"{name} is larger than the read budget; raise --read-budget-gb")
    m, t, full = ck.matrix(name, MATRIX_ELEMENTS, index)
    _finite(m, t.name)
    if side == "auto":
        if m.shape[1] == hidden == t.shape[0]:
            raise ReconError("the matrix is square: pass side='output' (what it writes) or 'input' (what it reads)")
        side = "output" if t.shape[0] == hidden else "input"
    if (t.shape[0] if side == "output" else t.shape[1]) != hidden:
        raise ReconError(f"{t.name} {list(t.shape)}: its {side} side is not the model width ({hidden})")
    if side == "output" and not full:
        raise ReconError(f"{t.name} is too large to load whole, which side='output' needs")
    a = m if side == "output" else m.T  # hidden x other
    # Randomized SVD: only the strongest few directions are needed.
    q = np.random.default_rng(0).standard_normal((a.shape[1], min(directions + 8, *a.shape))).astype(np.float32)
    q = np.linalg.qr(a @ q)[0]
    for _ in range(4):
        q = np.linalg.qr(a @ np.linalg.qr(a.T @ q)[0])[0]
    u, s, _ = np.linalg.svd(q.T @ a, full_matrices=False)
    dirs = (q @ u)[:, :directions]
    scores = vocab_m @ dirs
    scores -= scores.mean(axis=0)
    z = scores / np.maximum(scores.std(axis=0), 1e-30)
    out = []
    for j in range(dirs.shape[1]):
        order = np.argsort(-z[:, j])
        out.append({"singular_value": float(s[j]),
                    "positive": [{**_tok(ck, i), "z": round(float(z[i, j]), 2)} for i in order[:k]],
                    "negative": [{**_tok(ck, i), "z": round(float(z[i, j]), 2)} for i in order[::-1][:k]]})
    return {"name": t.name, "side": side, "unembedding": un.name, "sampled": not full, "directions": out,
            "note": "sign is arbitrary. This ignores later layers and the final norm, so it is suggestive only, "
                    "and least reliable in early layers. z above about 5 stands out from chance."}


def read_text(ck: Checkpoint, file: str, offset: int = 0, length: int = 8000) -> dict:
    if file not in ck.files or not file.endswith((".json", ".md", ".txt", ".jinja", ".py", ".yaml", ".yml")):
        raise ReconError("not a readable text file in this repo; overview lists other_files")
    size = ck.source.size(file)
    if offset >= size:
        raise ReconError(f"offset is past the end of the file ({size} bytes)")
    raw = ck.source.read(file, offset, min(length, size - offset))
    return {"file": file, "size": size, "offset": offset, "text": raw.decode("utf-8", "replace")}
